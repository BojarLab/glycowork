import pandas as pd
import numpy as np
import warnings
from functools import lru_cache
from itertools import permutations as iter_permutations
from math import comb, factorial
from collections import Counter
from scipy.special import digamma, polygamma, expit, log_expit, fdtrc, ncfdtr, stdtr, stdtrit, chdtr, chdtrc, entr, erf, erfc, gammaln, gammaincc, ndtr, ndtri, log_ndtr
rng = np.random.default_rng(42)
_log_sqrt_2pi = np.log(np.sqrt(2 * np.pi))  # what scipy's norm.logpdf subtracts, so log densities stay bit-identical
np.random.seed(0)
_leggauss = lru_cache(np.polynomial.legendre.leggauss)  # Gauss-Legendre nodes and weights per node count, for _studentized_range_sf


def cohen_d(x: np.ndarray | list[float], # comparison group containing numerical data
            y: np.ndarray | list[float], # comparison group containing numerical data
            paired: bool = False # whether samples are paired or not (e.g., tumor & tumor-adjacent tissue from same patient)
            ) -> tuple[float, float]:  # (Cohen's d, variance) where d: 0.2 small; 0.5 medium; 0.8 large effect size; +-inf (variance 0) when both groups, or the paired differences, are constant and differ
    "calculates effect size between two groups, for one feature or for a whole feature x sample frame"
    X, Y = np.atleast_2d(np.asarray(x, dtype = float)), np.atleast_2d(np.asarray(y, dtype = float))
    d, var_d = np.full(X.shape[0], np.nan), np.full(X.shape[0],
                                                    np.nan)  # a feature without two usable observations per group has no standardized effect; leaving it NaN is what the dense code produced anyway, minus the empty-slice warnings
    if paired:
        assert X.shape == Y.shape, "For paired samples, the size of x and y should be the same"
        diff = X - Y
        n = np.isfinite(diff).sum(axis = 1)
        ok = n > 1
        if ok.any():
            dok = diff if ok.all() else diff[ok]
            n = n[ok]
            dmean, dstd = (np.mean, np.std) if n.min() == dok.shape[1] else (np.nanmean, np.nanstd)
            mean_diff, diff_std = dmean(dok, axis = 1), dstd(dok, axis = 1, ddof = 1)
            # A degenerate difference has an unbounded standardized effect and no sampling variance left to report; below 1e-6 a standard deviation or mean difference is floating-point noise (CLR values of 0 +- 1e-16), which divided into a mean difference gave d ~ 1e15
            degenerate = diff_std < 1e-6
            d[ok] = np.where(degenerate, np.where(np.abs(mean_diff) <= 1e-6, 0.0, np.copysign(np.inf, mean_diff)),
                             mean_diff / np.where(degenerate, 1, diff_std))
            var_d[ok] = np.where(degenerate, 0.0, 1 / n + np.where(degenerate, 0, d[ok]) ** 2 / (2 * n))
    else:
        nx, ny = np.isfinite(X).sum(axis = 1), np.isfinite(Y).sum(axis = 1)
        ok = (nx > 1) & (ny > 1)
        if ok.any():
            Xok, Yok = (X if ok.all() else X[ok]), (Y if ok.all() else Y[ok])
            nx, ny = nx[ok], ny[ok]
            # np.nanstd/np.nanmean copy their entire input via numpy's _replace_nan even when nothing is missing, so the plain versions, which are exact then, are used instead
            xmean, xstd = (np.mean, np.std) if nx.min() == Xok.shape[1] else (np.nanmean, np.nanstd)
            ymean, ystd = (np.mean, np.std) if ny.min() == Yok.shape[1] else (np.nanmean, np.nanstd)
            sx, sy = xstd(Xok, axis = 1, ddof = 1), ystd(Yok, axis = 1, ddof = 1)
            mean_diff = xmean(Xok, axis = 1) - ymean(Yok, axis = 1)
            # The 1e-6 floor keeps floating-point noise out of the pooled SD (a site's only glycoform has CLR 0 +- 1e-16 in every sample); with both groups at the floor the effect is unbounded, as for a degenerate paired difference, and the floor reported it as the mean difference x 1e6 (richness 2 vs 3: d = 1e6)
            degenerate = (sx < 1e-6) & (sy < 1e-6)
            sx, sy = np.maximum(sx, 1e-6), np.maximum(sy, 1e-6)
            d[ok] = np.where(degenerate, np.where(np.abs(mean_diff) <= 1e-6, 0.0, np.copysign(np.inf, mean_diff)),
                             mean_diff / np.sqrt(
                                 ((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2)))
            var_d[ok] = np.where(degenerate, 0.0,
                                 (nx + ny) / (nx * ny) + np.where(degenerate, 0, d[ok]) ** 2 / (2 * (nx + ny)))
    return (d, var_d) if np.ndim(x) > 1 else (d[0], var_d[0])


def _average_ranks(x: np.ndarray # 1-D values
                   ) -> np.ndarray: # midranks from 1; all NaN if any value is NaN
    "Midranks, scipy's rankdata(x), bit-identical"
    if np.isnan(x).any():
        return np.full(len(x), np.nan)
    _, inverse, counts = np.unique(x, return_inverse = True, return_counts = True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _ttest_pvalue(x: np.ndarray, # comparison group containing numerical data, one feature or features as rows
                  y: np.ndarray, # comparison group containing numerical data, same layout, same order as x if paired
                  paired: bool = False, # whether samples are paired
                  scale_var: float = 0 # scale uncertainty of a sample's log-ratio, added to the variance; without it, the result is scipy's
                  ) -> float | np.ndarray: # two-sided p-value(s) of x against y
    "Welch's (or the paired) t-test p-value of one feature or each row, computed step by step as scipy's ttest_ind(x, y, equal_var = False, axis = -1) or ttest_rel(x, y, axis = -1) compute it, so bit-identical (a NaN gives NaN, and NaN-free input gives what nan_policy = 'omit' does), without their ~0.5 ms of per-call overhead that dominated the per-parent loops"
    x, y = np.asarray(x, dtype = float), np.asarray(y, dtype = float)
    if min(x.shape[-1], y.shape[-1]) < 2:
        return np.full(x.shape[:-1], np.nan) if x.ndim > 1 else np.nan
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        if paired:
            d, n = x - y, x.shape[-1]
            t_stat = np.divide(np.mean(d, axis = -1) - 0.0, np.sqrt((np.mean((d - np.mean(d, axis = -1, keepdims = True)) ** 2, axis = -1) * np.divide(n, n - 1) + 2 * scale_var) / n))
            return 2 * stdtr(np.asarray(n - 1, dtype = float), -np.abs(t_stat))
        nx, ny = x.shape[-1], y.shape[-1]
        vx = (np.mean((x - np.mean(x, axis = -1, keepdims = True)) ** 2, axis = -1) * np.divide(nx, nx - 1) + scale_var) / nx
        vy = (np.mean((y - np.mean(y, axis = -1, keepdims = True)) ** 2, axis = -1) * np.divide(ny, ny - 1) + scale_var) / ny
        dof = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1))
        t_stat = np.divide(np.mean(x, axis = -1) - np.mean(y, axis = -1), np.sqrt(vx + vy))
    return 2 * stdtr(np.where(np.isnan(dof), 1., dof), -np.abs(t_stat))


def _studentized_range_sf(q: np.ndarray, # studentized range statistics (absolute mean differences over their standard errors)
                          k: int, # number of groups
                          df: float # residual degrees of freedom
                          ) -> np.ndarray: # upper-tail probabilities, as scipy's studentized_range.sf(q, k, df)
    "studentized range survival function, scipy's studentized_range.sf(q, k, df), as one fixed Gauss-Legendre double integral vectorized over q: P(range > w) is integrated as k * phi(z) * (Phi(z)^(k-1) - (Phi(z) - Phi(z - w))^(k-1)), which has no cancellation, so p-values keep a relative error below 2e-10 down to 1e-100, where scipy's 1 - cdf (absolute tolerance 1e-11) gives noise below 1e-11; ~13x faster than scipy's adaptive integrals, which took 99% of many-group get_glycanova runs"
    q = np.asarray(q, dtype = float)
    if q.ndim == 1 and q.size > 64:  # bounds the (cells, 96, 96) work arrays to ~5 MB each
        return np.concatenate([_studentized_range_sf(c, k, df) for c in np.array_split(q, -(-q.size // 64))])
    q, (xl, wl), (xr, wr), (xz, wz) = q[..., None], _leggauss(32), _leggauss(64), _leggauss(96)
    with np.errstate(divide = 'ignore', invalid = 'ignore', over = 'ignore'):
        # outer integral over u = log(s), s = chi_df / sqrt(df), in two panels split where s^df * exp(-df * s^2 / 2 - (q * s)^2 / 4) peaks: left of it the integrand only grows like exp(df * u), the peak of the chi density times P(range > q * s) lies right of it
        mid = 0.5 * np.log(max(df - 1, 0.5) / (df + q ** 2 / 2))
        # past s = W / q, P(range > q * s) <= k^2 * exp(-W^2 / 4) is below 1e-17 of a lower bound on the result (chi-square cdf series at s = 1 / q), which matters for large q at small df
        W = 2 * np.sqrt(2 * np.log(k) + 40 + gammaln(df / 2 + 1) - df / 2 * np.log(df / 2) + df / 2 + df * np.log(np.maximum(q, 1)))
        lo, hi = mid - 30 / df - 10 / np.sqrt(df), np.maximum(np.minimum(min(0.5 * np.log(2 + 100 / df), 10 / np.sqrt(df)), np.log(W / q)), mid + 1 / np.sqrt(df))
        u = np.concatenate([(mid - lo) / 2 * xl + (mid + lo) / 2, (hi - mid) / 2 * xr + (hi + mid) / 2], axis = -1)
        wts = np.concatenate([(mid - lo) / 2 * wl, (hi - mid) / 2 * wr], axis = -1) * np.exp(np.log(2) + df / 2 * np.log(df / 2) - gammaln(df / 2) + df * u - df * np.exp(2 * u) / 2)
        # inner integral P(range > w) = k * int phi(z) * (Phi(z)^(k-1) - (Phi(z) - Phi(z - w))^(k-1)) dz, which has no cancellation; its mass lies within 8 of w / 2
        w = (q * np.exp(u))[..., None] / 2
        z = w + 8 * xz
        tail = erfc(np.abs(z) / np.sqrt(2)) / 2
        a, upper = np.where(z < 0, tail, 1 - tail), np.where(z < 0, 1 - tail, tail)
        inner = np.exp(-z ** 2 / 2) * a ** (k - 1) * -np.expm1((k - 1) * np.log1p(-upper[..., ::-1] / a))
        sf = np.sum(wts * (8 * k / np.sqrt(2 * np.pi)) * (inner @ wz), axis = -1)
    return np.where(np.isposinf(q[..., 0]), 0.0, np.clip(sf, 0, 1))


def _studentized_range_isf(alpha: float, # upper-tail probability
                           k: int, # number of groups
                           df: float # residual degrees of freedom
                           ) -> float: # the q with _studentized_range_sf(q, k, df) = alpha, scipy's studentized_range.ppf(1 - alpha, k, df)
    "Upper quantile of the studentized range, by the Illinois method on the log of its survival function"
    a, b, fa, fb = 1e-3, 5.0, np.log(1 / alpha), np.log(_studentized_range_sf(np.array([5.0]), k, df)[0] / alpha)
    while fb > 0:
        a, b, fa = b, 2 * b, fb
        fb = np.log(_studentized_range_sf(np.array([b]), k, df)[0] / alpha)
    for _ in range(60):
        c = b - fb * (b - a) / (fb - fa)
        fc = np.log(_studentized_range_sf(np.array([c]), k, df)[0] / alpha)
        if abs(fc) < 1e-11 or abs(b - a) < 1e-10:
            return c
        if fc * fb < 0:
            a, fa = b, fb
        else:
            fa /= 2
        b, fb = c, fc
    return b


def _logistic_fit(X: np.ndarray, # samples as rows, features as columns
                  y: np.ndarray, # 0 or 1 per sample
                  C: float = 1.0, # inverse strength of the penalty on the coefficients and the intercept
                  l1: bool = False # L1 penalty instead of L2
                  ) -> tuple[np.ndarray, float]: # (coefficients, intercept)
    "Logistic regression minimizing penalty + C * log loss, by Newton steps: under L1 on the features that are nonzero or most violate optimality, within the orthant of their signs, which reaches the exact zeros of the optimum in a few dozen small solves"
    s, Z = 2.0 * np.asarray(y) - 1, np.column_stack([X, np.ones(len(X))])

    def objective(v):
        return (np.abs(v).sum() if l1 else 0.5 * v @ v) - C * log_expit(s * (Z @ v)).sum()

    w = np.zeros(Z.shape[1])
    f = objective(w)
    for _ in range(500):
        q = expit(-s * (Z @ w))
        g = -C * Z.T @ (s * q)
        if l1:
            # the smallest subgradient of each coordinate
            violation = np.where(w != 0, np.abs(g + np.sign(w)), np.maximum(np.abs(g) - 1, 0))
            if violation.max() <= 1e-6:
                break
            active = w != 0
            if not (violation[active] > 1e-6).any() or violation[~active].max(initial = 0) > 10 * violation[active].max():
                active[np.argmax(np.where(active, 0, violation))] = True
            idx = np.flatnonzero(active)
            signs = np.where(w[idx] != 0, np.sign(w[idx]), -np.sign(g[idx]))
            grad = g[idx] + signs
        else:
            idx, signs, grad = np.arange(len(w)), 0, g + w
            if np.abs(grad).max() <= 1e-8:
                break
        hessian = C * (Z[:, idx].T * (q * (1 - q))) @ Z[:, idx]
        hessian[np.diag_indices_from(hessian)] += 1e-10 * (1 + np.trace(hessian) / len(idx)) if l1 else 1
        step, direction = 1.0, np.linalg.solve(hessian, -grad)
        while step >= 1e-10:
            new = w.copy()
            new[idx] = w[idx] + step * direction
            if l1:
                new[idx] = np.where(new[idx] * signs < 0, 0, new[idx])  # a coordinate that leaves its orthant stops at zero
            fnew = objective(new)
            if fnew <= f + 1e-4 * step * min(grad @ direction, 0):
                break
            step /= 2
        if step < 1e-10:
            break
        w, f = new, fnew
    return w[:-1], w[-1]


class LogisticModel:
    "A fitted binary logistic regression"
    def __init__(self, coef: np.ndarray, intercept: float) -> None:
        self.coef_, self.intercept_ = np.atleast_2d(coef), np.array([intercept])
        self.classes_ = np.array([0, 1])

    def decision_function(self, X: np.ndarray # samples as rows, features as columns
                          ) -> np.ndarray: # log-odds of the second class per sample
        "Log-odds of the second class"
        return np.asarray(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X: np.ndarray # samples as rows, features as columns
                      ) -> np.ndarray: # probability of each class, samples as rows
        "Class probabilities"
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray # samples as rows, features as columns
                ) -> np.ndarray: # 0 or 1 per sample
        "Most likely class"
        return (self.decision_function(X) > 0).astype(int)


def mahalanobis_distance(x: np.ndarray | pd.DataFrame, # comparison group containing numerical data
                         y: np.ndarray | pd.DataFrame, # comparison group containing numerical data
                         paired: bool = False # whether samples are paired (e.g., tumor & tumor-adjacent tissue)
                         ) -> float: # Mahalanobis distance effect size
    "calculates effect size between two groups in a multivariate comparison"
    if paired:
        assert x.shape == y.shape, "For paired samples, the size of x and y should be the same"
        x = np.array(x) - np.array(y)
        y = np.zeros_like(x)
    x, y = np.asarray(x), np.asarray(y)
    pooled_cov_inv = np.linalg.pinv(np.cov(x) if paired else (np.cov(x) + np.cov(y)) / 2)
    diff_means = (np.mean(y, axis = 1) - np.mean(x, axis = 1)).reshape(-1, 1)
    mahalanobis_d = np.sqrt(np.clip(diff_means.T @ pooled_cov_inv @ diff_means, 0, None))
    return mahalanobis_d[0][0]


def _roc_curve(y: np.ndarray, # 0 or 1 per sample
               scores: np.ndarray # higher means more likely 1
               ) -> tuple[np.ndarray, np.ndarray]: # (false positive rates, true positive rates)
    "ROC curve without its collinear points, scikit-learn's roc_curve(y, scores)[:2], bit-identical"
    order = np.argsort(scores, kind = 'mergesort')[::-1]
    y, scores = np.asarray(y)[order], np.asarray(scores)[order]
    at = np.r_[np.flatnonzero(np.diff(scores)), y.size - 1]
    tps = np.cumsum(y)[at]
    fps = at + 1 - tps
    if len(fps) > 2:
        keep = np.flatnonzero(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])
        fps, tps = fps[keep], tps[keep]
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        return np.r_[0, fps] / fps[-1], np.r_[0, tps] / tps[-1]


def _roc_auc(y: np.ndarray, # 0 or 1 per sample
             scores: np.ndarray # higher means more likely 1
             ) -> float: # area under the ROC curve, scikit-learn's roc_auc_score(y, scores)
    "Area under the ROC curve, by the trapezoid rule over _roc_curve"
    fpr, tpr = _roc_curve(y, scores)
    return float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())


def mahalanobis_variance(x: np.ndarray | pd.DataFrame, # comparison group containing numerical data
                         y: np.ndarray | pd.DataFrame, # comparison group containing numerical data
                         paired: bool = False,  # whether samples are paired (e.g., tumor & tumor-adjacent tissue)
                         random_state: int | np.random.Generator | None = None  # unused, since the variance is analytic; kept so existing calls keep working
                         ) -> float:  # variance of Mahalanobis distance
    "Approximates the sampling variance of the Mahalanobis distance as that of Cohen's d: 1/n + D^2/(2n) for paired, (n1 + n2)/(n1 n2) + D^2/(2(n1 + n2)) for unpaired samples"
    # Bootstrapping from the pooled samples measured the spread between random mixtures of both groups (no difference) and broke the pairs, which underestimated a real effect's variance 3-7x; resampling within groups explodes at small n, where the pseudo-inverse of a resampled covariance with ties is near-singular
    d, n1, n2 = mahalanobis_distance(x, y, paired = paired), np.shape(x)[1], np.shape(y)[1]
    return float(1 / n1 + d ** 2 / (2 * n1) if paired else (n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))


def variance_stabilization(data: pd.DataFrame, # dataframe with glycans/motifs as indices and samples as columns
                           groups: list[list[str]] | None = None # list containing lists of column names of samples from same group for group-specific normalization; otherwise global
                           ) -> pd.DataFrame: # normalized dataframe in same format as input
    "performs variance stabilization normalization"
    # Apply log1p transformation
    data = np.log1p(data)
    # Scale data to have zero mean and unit variance
    if groups is None:
        data = (data - data.mean(axis = 0)) / data.std(axis = 0, ddof = 1).replace(0, 1)
    else:
        for group in groups:
            group_data = data[group]
            data[group] = (group_data - group_data.mean(axis = 0)) / group_data.std(axis = 0, ddof = 1).replace(0, 1)
    return data


class MissForest:
    def __init__(self, regressor: 'RandomForestRegressor | None' = None, # estimator object for each imputation
                 max_iter: int = 5, # number of iterations for imputation process
                 tol: float = 1e-5, # convergence tolerance
                 circadian: bool = False, # initialize missing values from the same feature's median at the same circadian phase
                 timepoints: int | list | np.ndarray | None = None, # number of timepoints, or explicit time values per column (required if circadian)
                 periods: list[int] | None = None,  # cycle lengths to encode (e.g., [12, 24]) (only relevant if circadian)
                 interval: int = 1,  # time units between experimental timepoints (only relevant if circadian)
                 replicates: int = 1,  # replicates per timepoint (only relevant if circadian)
                 random_state: int | np.random.Generator | None = None  # optional random state for reproducibility
                 ) -> None:
        "A class to perform MissForest imputation adapted from https://github.com/yuenshingyan/MissForest"
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError as e:
            raise ImportError("MissForest needs scikit-learn: pip install scikit-learn") from e
        seed = random_state if random_state is None or isinstance(random_state, (int, np.integer)) else int(np.random.default_rng(random_state).integers(2 ** 32))
        self.regressor = regressor if regressor is not None else RandomForestRegressor(random_state = seed)
        self._auto_n_jobs = regressor is None
        self.max_iter = max_iter
        self.tol = tol
        self.circadian = circadian
        self.timepoints = timepoints
        self.periods = periods if periods is not None else [24]
        self.interval = interval
        self.replicates = replicates

    def fit_transform(self, X: pd.DataFrame # input dataframe with missing values
                      ) -> pd.DataFrame: # imputed dataframe
        "Replace missing values using the MissForest algorithm, blended with left-censored draws wherever missingness is intensity-dependent (MNAR)"
        from sklearn.linear_model import LogisticRegression
        # Step 1: Initialization
        # Keep track of where NaNs are in the original dataset
        X_nan = X.isnull()
        if self._auto_n_jobs:
            self.regressor.n_jobs = -1 if X.shape[0] >= 150 else 1
        # Replace NaNs with row medians (each glycan's median across its observed samples)
        row_medians = X.median(axis = 1)
        # Intensity-dependent missingness: features sitting near the detection limit are missing not at random, which random forest (an MAR method) systematically over-imputes towards the feature median
        logX = np.log2(X.mask(X <= 0))
        feat_mu = logX.median(axis = 1)
        w, fit_idx = pd.Series(1.0, index = X.index), feat_mu.notna()
        y = X_nan.loc[fit_idx].values.ravel().astype(int)
        if fit_idx.sum() > 5 and len(y) and 0 < y.mean() < 1 and feat_mu[fit_idx].std() > 0:
            z = ((feat_mu[fit_idx] - feat_mu[fit_idx].mean()) / feat_mu[fit_idx].std()).values.reshape(-1, 1)
            lr = LogisticRegression().fit(np.repeat(z, X.shape[1], axis = 0), y)
            p = lr.predict_proba(z)[:, 1]
            # Missingness that persists at the high-intensity end is the intensity-independent (MAR) baseline; only the excess over it is attributed to censoring
            p0 = lr.predict_proba(np.array([[np.quantile(z, 0.95)]]))[0, 1]
            w[fit_idx] = np.clip((p - p0) / np.maximum(p, 1e-9), 0, 1)
        else:
            w[fit_idx] = 0.0
        # Per-sample detection limit from robust column statistics, so a heavy left tail of sentinel values cannot drag it down
        med_c = logX.median(axis = 0)
        mad_c = ((logX - med_c).abs().median(axis = 0) * 1.4826).replace(0, np.nan).fillna(logX.std(axis = 0, ddof = 1)).fillna(1.0)
        b = ndtr(-1.6)
        mnar = pd.DataFrame(np.nan, index = X.index, columns = X.columns, dtype = float)
        for col in X.columns[X_nan.any().values]:  # a column without missing cells gets no censored draws, and on a wide cohort looking that up per column dominated this loop
            idx = X_nan.index[X_nan[col].values]
            if not len(idx):
                continue
            # Spread the censored draws across the truncated left tail by feature intensity, so they keep rank order and variance instead of collapsing onto a single constant
            r = np.argsort(np.argsort(feat_mu.reindex(idx).fillna(-np.inf).values, kind = 'stable'), kind = 'stable') + 1
            mnar.loc[idx, col] = ndtri((r - 0.5) / len(idx) * b) * mad_c[col] + med_c[col]
        mnar, wv = np.exp2(mnar), w.values[:, None]
        if self.circadian and self.timepoints is None:
            raise ValueError(
                "circadian = True requires timepoints: either the number of timepoints or the explicit time value of each column.")
        if self.circadian:
            time_values = np.array(self.timepoints) if isinstance(self.timepoints, (list, np.ndarray)) \
                else np.repeat(np.arange(self.timepoints) * self.interval, self.replicates)[:X.shape[1]]
            phases = time_values % max(self.periods)
            X_transform = X.copy()
            # Phase-aware fill: use same glycan's median at same circadian phase
            for phase in np.unique(phases):
                phase_cols = X.columns[phases == phase]
                phase_medians = X[phase_cols].median(axis = 1)
                for col in phase_cols:
                    X_transform[col] = X[col].fillna(phase_medians)
            # Fall back to global row median if all same-phase values are also NaN
            X_transform = X_transform.where(X_transform.notna(), row_medians, axis = 0).copy()
        else:
            X_transform = X.where(~X_nan, row_medians, axis = 0).copy()  # the row-aligned fill in one pass instead of one fillna per sample column; the copy consolidates the result into one block, as apply did, since downstream reductions depend on that layout
        # Start the iterations from the MNAR-aware prior, so the forest is not anchored at the far-too-high feature median for censored values
        X_transform = X_transform.mask(X_nan, pd.DataFrame(
            np.exp2(wv * np.log2(mnar.values) + (1 - wv) * np.log2(np.maximum(X_transform.values, 1e-9))),
            index = X.index, columns = X.columns))
        # Sort columns by the number of NaNs (ascending)
        sorted_columns = X_nan.sum().sort_values().index
        for _ in range(self.max_iter):
            total_change = 0
            # Step 2: Imputation
            for column in sorted_columns:
                missing_idx = X_nan[column]
                if missing_idx.any():  # if column has missing values in original dataset
                    # Split data into observed and missing for the current column
                    observed = X_transform.loc[~missing_idx]
                    missing = X_transform.loc[missing_idx]
                    features = observed.drop(columns = column)
                    if features.notna().any().any():
                        # Use other columns to predict the current column
                        self.regressor.fit(features, observed[column])
                        y_missing_pred = self.regressor.predict(missing.drop(columns = column))
                        # Pull the prediction back towards the left-censored draw in proportion to how much of this feature's missingness is intensity-driven
                        wm, mn = w[missing_idx].values, mnar.loc[missing_idx, column].values
                        y_missing_pred = np.exp2(
                            wm * np.log2(mn) + (1 - wm) * np.log2(np.maximum(y_missing_pred, 1e-9)))
                        # Replace missing values in the current column with predictions
                        total_change += np.sum(np.abs(X_transform.loc[missing_idx, column] - y_missing_pred))
                        X_transform.loc[missing_idx, column] = y_missing_pred
            # Convergence has to be judged against the scale of the values being imputed, or an absolute threshold on a sum of abundances is never met and every pass is always paid for
            if total_change < self.tol * max(np.abs(X_transform.values[X_nan.values]).sum(), 1.0):
                break  # Break out of the loop if converged
        # Avoiding zeros
        X_transform += 1e-6
        return X_transform


def _factor_fit(L: np.ndarray, # log2 abundances, glycans as rows and samples as columns
                W: np.ndarray, # 1 where a cell enters the fit, 0 where it is missing or held out
                F: np.ndarray, # centered per-glycan counts of each biosynthetic step; may have zero columns
                rank: int, # number of free latent factors on top of the biosynthetic loadings
                beta: float, # ridge penalty on the per-sample biosynthetic step activities
                tol: float = 1e-6, # stop once no fitted value moves by more than this in a round
                max_iter: int = 1000, # alternating least squares rounds at most
                prior: tuple[np.ndarray, np.ndarray] | None = None # optional Gaussian prior on each glycan intercept: (mean, weight in units of one fitted cell)
                ) -> np.ndarray: # fitted log2 abundance for every cell
    "Fits L_ij = mu_i + b_j + F_i.A_j + U_i.V_j by ridge-penalized alternating least squares, with F the known biosynthetic loadings and A_j the step activities of sample j"
    n, m = L.shape
    r, k = max(0, min(rank, m - 2, n)), F.shape[
        1]  # the SVD below has min(n, m) components, so a single glycan cannot carry more factors
    Lz = np.where(W > 0, L, 0)
    pm, pw = prior if prior is not None else (0.0, 0.0)
    mu = (Lz.sum(axis = 1) + pw * pm) / np.maximum(W.sum(axis = 1) + pw, 1 if prior is None else 1e-9)  # with a prior, a glycan without usable cells starts at its prior mean
    U, s, Vt = np.linalg.svd(np.where(W > 0, L - mu[:, None], 0), full_matrices = False)
    U, V = U[:, :r] * np.sqrt(s[:r]), Vt[:r].T * np.sqrt(s[:r])
    # a vanishing ridge on the intercepts keeps a glycan or sample without any usable cell solvable
    pen_sample, pen_glycan = np.diag([1e-6] + [beta] * k + [1.0] * r), np.diag([1e-6] + [1.0] * r)
    # Shifting mu by c - F.a - U.v and b, A, V by -c, a, v (or U by u and b by -V.u) changes no fitted value, only the ridges and the prior see it, and plain rounds
    # crawled along it: 30 stopped up to 2.3 log2 short of the optimum, which took up to 9,000; every round now also takes the best shift, solved for exactly
    om = 1e-6 + np.broadcast_to(pw, (n,))
    q, pen_shift = np.broadcast_to(pw * pm, (n,)) / om, m * np.diag([1e-6] + [beta] * k + [1.0] * r)
    # Glycans measured in the same samples share their normal equations, which are formed once per such pattern. The large work arrays are made by the first round's
    # expressions and refilled in place: their memory layout (that of L, often column-major from pandas) decides how matmul hands them to BLAS, and so the last bits
    Wu, inv = np.unique(W, axis = 0, return_inverse = True)
    inv, WD, WS, E, Ey, R, R_old = inv.ravel(), None, None, None, None, None, None
    for _ in range(max_iter):
        D = np.column_stack([np.ones(n), F, U])
        E = (Lz - mu[:, None]) * W if E is None else np.multiply(np.subtract(Lz, mu[:, None], out = E), W, out = E)
        if WD is None:  # each mask is laid out like its product, so a refill runs over whole rows instead of one design row at a time
            WD = D.T * W.T[:, None]
            WDm = np.empty_like(WD, dtype = bool)
            WDm[...] = W.T[:, None] > 0
        else:
            np.multiply(D.T, WDm, out = WD)
        lhs = WD @ D
        lhs += pen_sample
        sol = np.linalg.solve(lhs, (E.T @ D)[..., None])[..., 0]
        b, A, V = sol[:, 0], sol[:, 1:1 + k], sol[:, 1 + k:]
        S = np.column_stack([np.ones(m), V])
        if WS is None:
            WS = S.T * Wu[:, None]
            WSm = np.empty_like(WS, dtype = bool)
            WSm[...] = Wu[:, None] > 0
        else:
            np.multiply(S.T, WSm, out = WS)
        G = (WS @ S)[inv]
        G += pen_glycan
        if Ey is None:
            Ey = W * (Lz - b - F @ A.T)
        else:
            np.subtract(Lz, b, out = Ey)
            if k:
                Ey -= F @ A.T
            Ey *= W
        y = Ey @ S
        if prior is not None:  # the prior enters as one more cell of its weight at its mean, on the intercept only
            G[:, 0, 0] += prior[1]
            y[:, 0] += prior[1] * prior[0]
        theta = np.linalg.solve(G, y[..., None])[..., 0]
        mu, U = theta[:, 0], theta[:, 1:]
        H = np.column_stack([np.ones(n), -F, -U])
        g = np.linalg.solve((H.T * om) @ H + pen_shift, (H.T * om) @ (q - mu) + np.concatenate([[1e-6 * b.sum()], -beta * A.sum(axis = 0), -V.sum(axis = 0)]))
        mu, b, A, V = mu + H @ g, b - g[0], A + g[1:1 + k], V + g[1 + k:]
        u = np.linalg.solve(n * np.eye(r) + 1e-6 * V.T @ V, 1e-6 * V.T @ b - U.sum(axis = 0))
        U, b = U + u, b - V @ u
        R_old, R = R, (mu[:, None] + b if R_old is None else np.add(mu[:, None], b, out = R_old))
        R += F @ A.T if k else 0.0  # as adding the empty product's zeros does
        R += U @ V.T
        if R_old is not None and np.abs(np.subtract(R, R_old, out = E), out = E).max() < tol:
            break
    return R


def _detection_fit(L: np.ndarray, # log2 abundances, NaN where missing
                   M: np.ndarray, # boolean mask of the cells that count as non-detections
                   R: np.ndarray, # predicted log2 abundance for every cell
                   sigma: float, # prediction error of R
                   lmin: np.ndarray # lowest observed log2 value of each sample
                   ) -> np.ndarray: # (logit pi, d, log s)
    "Fits P(missing | y) = pi + (1 - pi) * Phi((lmin_j + d - y) / s), a constant random dropout rate plus soft censoring below each sample's detection limit, with y ~ N(R, sigma^2), by maximum likelihood of the missingness pattern"
    from scipy.optimize import minimize
    O = ~(M | np.isnan(L))

    def nll(p):
        pi, s = expit(p[0]), np.exp(np.clip(p[2], -10, 10))
        sc = np.sqrt(sigma ** 2 + s ** 2)
        z = (lmin + p[1] - R) / sc
        cdf = ndtr(z)
        q = pi + (1 - pi) * cdf
        free = (q > 1e-9) & (q < 1 - 1e-9)
        q = np.clip(q, 1e-9, 1 - 1e-9)
        # d log L / d q, zero where the clip holds q
        score = free * (M / q - O / (1 - q))
        density = (1 - pi) * np.exp(-z ** 2 / 2 - _log_sqrt_2pi) * score
        return -(np.log(q[M]).sum() + np.log1p(-q[O]).sum()), -np.array([(pi * (1 - pi) * (1 - cdf) * score).sum(), density.sum() / sc, -(density * z).sum() * (s / sc) ** 2])

    return min((minimize(nll, x0, jac = True, method = 'L-BFGS-B', bounds = [(None, None), (None, None), (-10, 10)]) for x0 in ([-2, 0, 0], [0, 1, -1], [-4, -1, 0.5])), key = lambda o: o.fun).x


def _censored_mean(R: np.ndarray, # predicted log2 abundance
                   lmin: np.ndarray, # lowest observed log2 value of each sample
                   p: np.ndarray, # (logit pi, d, log s) from _detection_fit
                   sigma: float # spread of y around R
                   ) -> np.ndarray: # E[y | missing] for every cell
    "Mean of y ~ N(R, sigma^2) given that it was missed under the selection model of _detection_fit"
    sc = np.sqrt(sigma ** 2 + np.exp(2 * np.clip(p[2], -10, 10)))
    z = (lmin + p[1] - R) / sc
    # in log space: far above the detection limit pdf(z) and cdf(z) underflow together, and pi can be 0, so the direct ratio is 0/0
    return R - sigma ** 2 / sc * np.exp(log_expit(-p[0]) - z ** 2 / 2 - _log_sqrt_2pi - np.logaddexp(log_expit(p[0]), log_expit(-p[0]) + log_ndtr(z)))


def _censored_levels(L: np.ndarray, # log2 abundances, NaN where missing
                     M: np.ndarray, # boolean mask of the cells that count as non-detections
                     b: np.ndarray, # per-sample offsets, centered
                     sw: float, # spread of a glycan around its level across samples
                     lmin: np.ndarray, # lowest observed log2 value of each sample
                     rng: np.random.Generator, # draws the glycans the parameters are fitted on, for large tables
                     grid_n: int = 240, # grid points for each glycan's level
                     max_glycans: int = 2000 # glycans the five parameters are fitted on; their per-glycan posteriors are computed for all
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: # (level grid, parameters, log-posterior of each glycan's level from all its cells, from its non-detections alone)
    "Empirical Bayes over glycan levels: y_ij = mu_i + b_j + e (sd sw), mu_i ~ N(m0, s0^2), and each cell missed as in _detection_fit; the population and selection parameters are fitted jointly on the marginal likelihood, so glycans never or rarely detected inform how low glycan levels go"
    from scipy.optimize import minimize
    n, m = L.shape
    O = ~np.isnan(L)
    Lb = np.where(O, L - b, np.nan)
    grid = np.linspace(np.nanmin(Lb) - 20, np.nanmax(Lb) + 5, grid_n)
    rows = np.arange(n) if n <= max_glycans else np.sort(rng.choice(n, max_glycans, replace = False))
    cnt, S1, S2 = O.sum(axis = 1), np.nansum(Lb, axis = 1), np.nansum(Lb ** 2, axis = 1)
    # the observed values are Gaussian in the level, so their log-likelihood on the grid is quadratic in it, from per-glycan sums
    gauss = -(S2[:, None] - 2 * S1[:, None] * grid + cnt[:, None] * grid ** 2) / (2 * sw ** 2) - cnt[:, None] * np.log(sw * np.sqrt(2 * np.pi))
    Mf, Y = M.astype(float), np.where(O, L, 0.0)
    gr, Mr, Yr, Or, floor = gauss[rows], Mf[rows], Y[rows], O[rows], np.log1p(-np.exp(-1e-12))

    def level_terms(t):
        "log P(missed | level) of each sample on the grid, and the log prior of the levels, with what the gradient reuses"
        lpi, l1pi, s, s0 = log_expit(t[2]), log_expit(-t[2]), np.exp(np.clip(t[4], -10, 10)), np.exp(np.clip(t[1], -5, 5))
        sc = np.sqrt(sw ** 2 + s ** 2)
        z, u = (lmin + t[3] - b - grid[:, None]) / sc, (grid - t[0]) / s0
        return np.logaddexp(lpi, l1pi + log_ndtr(z)), -u ** 2 / 2 - _log_sqrt_2pi - np.log(s0), lpi, l1pi, s, s0, sc, z, u

    def nll(t):
        lq, prior, lpi, l1pi, s, s0, sc, z, u = level_terms(t)
        a = gr + Mr @ lq.T + prior
        mx = a.max(axis = 1, keepdims = True)
        w = np.exp(a - mx)
        total = w.sum(axis = 1, keepdims = True)
        # w: each glycan's posterior over the grid, which weighs the derivatives of its log-likelihood
        w, cens = w / total, np.exp(l1pi - z ** 2 / 2 - _log_sqrt_2pi - lq)
        wg, W = w.sum(axis = 0), w.T @ Mr
        zy = (lmin + t[3] - Yr) / s
        ldet = log_ndtr(-zy)
        live = Or & (l1pi + ldet > floor)  # log P(detected | y), floored as far below a real observation as 1 - 1e-12 of missing
        haz = np.where(live, np.exp(-zy ** 2 / 2 - _log_sqrt_2pi - ldet), 0.0)
        grad = [(wg * u).sum() / s0, (wg * (u ** 2 - 1)).sum(), (W * np.exp(lpi + l1pi + log_ndtr(-z) - lq)).sum() - expit(t[2]) * live.sum(),
                (W * cens).sum() / sc - haz.sum() / s, -(W * cens * z).sum() * (s / sc) ** 2 + (haz * zy).sum()]
        return -(mx.sum() + np.log(total).sum() + np.where(Or, np.maximum(l1pi + ldet, floor), 0.0).sum()), -np.array(grad)

    lv = np.where(cnt > 0, S1 / np.maximum(cnt, 1), np.nan)
    start = rows[cnt[rows] > 0]  # the selection model of the observed-only levels as a starting point
    x0 = [np.nanmean(lv) - 1, np.log(np.nanstd(lv) + 0.5), *_detection_fit(L[start], M[start], lv[start, None] + b, sw, lmin)]
    # the detection limit is at least 0.1 log2 soft: harder, the likelihood rises towards a threshold at each sample's lowest measured value (d -> 0, s -> 0), where
    # a measured cell's detection term is a step, and where L-BFGS-B stopped depended on rounding (11 of 26 shipped tables; a 1e-12 change moved imputations 0.03 log2)
    t = min((minimize(nll, x, jac = True, method = 'L-BFGS-B', bounds = [(None, None), (-5, 5), (None, None), (None, None), (np.log(0.1), 10)]) for x in (x0, [x0[0] - 2, x0[1] + 0.5, -3, 0, 0])), key = lambda o: o.fun).x
    lq, prior = level_terms(t)[:2]
    missed = Mf @ lq.T + prior
    return grid, t, gauss + missed, missed


def _partner_fit(L: np.ndarray, # log2 abundances, glycans as rows and samples as columns
                 O: np.ndarray, # boolean mask of the cells that may be used
                 k: int = 10, # partner glycans per glycan
                 iters: int = 10 # rounds in which imputed partners feed back
                 ) -> np.ndarray: # predicted log2 abundance for every cell
    "Predicts each cell from the k glycans whose log-ratio to it is most stable across samples, shifted by that mean ratio and weighted by its stability"
    n, m = L.shape
    Oi = O.astype(float)
    Lz = np.where(O, L, 0)
    Lz2 = Lz ** 2
    K, var_k, R = np.zeros((n, min(k, n)), dtype = int), np.zeros((n, min(k, n))), np.zeros((n, min(k, n)))
    step = max(1, int(1e7 // n))  # rows per block, so the n x n pairwise statistics of large glycoproteomics tables (tens of thousands of glycoforms) never sit in memory at once
    # the blocks are made once and refilled in place rather than allocated anew for each of the hundreds of blocks of a large table
    Qb, S1b, S2b, Tb, Mb = (np.empty((min(step, n), n)) for _ in range(5))
    Bb, Fb, Lb, Eb = (np.empty((min(step, n), n), dtype = bool) for _ in range(4))
    for s in range(0, n, step):
        b = slice(s, min(s + step, n))
        h = b.stop - b.start
        # co-observed sums of each pairwise log-ratio and its square, as matrix products instead of an n x n x samples tensor; the same operations as (S2 - S1 * mean) / (Q - 1) in the same order
        Q, S1, S2, T, mean = np.matmul(Oi[b], Oi.T, out = Qb[:h]), np.matmul(Lz[b], Oi.T, out = S1b[:h]), np.matmul(Lz2[b], Oi.T, out = S2b[:h]), np.matmul(2 * Lz[b], Lz.T, out = Tb[:h]), Mb[:h]  # (2 * Lz[b]) @ Lz.T as before: Lz[b] @ Lz.T of a whole-table block is one buffer times its transpose, which numpy hands to BLAS syrk, rounding differently
        S1 -= np.matmul(Oi[b], Lz.T, out = mean)
        S2 += np.matmul(Oi[b], Lz2.T, out = mean)
        S2 -= T
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            np.divide(S1, Q, out = mean)
            Q -= 1
            var = np.divide(np.subtract(S2, np.multiply(S1, mean, out = T), out = T), Q, out = T)
        bad = np.less(Q, 2, out = Bb[:h])
        bad |= np.logical_not(np.isfinite(var, out = Fb[:h]), out = Fb[:h])
        bad[np.arange(h), np.arange(b.start, b.stop)] = True
        np.copyto(var, np.inf, where = bad)
        # rounded, so that ratios equally stable in exact arithmetic tie, as on data rounded to 0.1 %, instead of being ordered by the rounding of the sums above
        np.round(var, 10, out = var)
        # the k most stable partners as a stable argsort would order them (ties by index), from a partition instead of sorting every row in full, which took half of the imputation on large glycoproteomics tables;
        # where more partners tie at the k-th value than places are left, the first ones by position take them, and only those rows need the running count
        np.copyto(S2, var)
        S2.partition(K.shape[1] - 1, axis = 1)
        less, tie = np.less(var, S2[:, K.shape[1] - 1:K.shape[1]], out = Lb[:h]), np.equal(var, S2[:, K.shape[1] - 1:K.shape[1]], out = Eb[:h])
        need = K.shape[1] - less.sum(axis = 1)
        sel, crowded = np.logical_or(less, tie, out = Fb[:h]), np.flatnonzero(tie.sum(axis = 1) > need)
        sel[crowded] = less[crowded] | (tie[crowded] & (np.cumsum(tie[crowded], axis = 1) <= need[crowded, None]))
        idx = np.nonzero(sel)[1].reshape(-1, K.shape[1])
        K[b] = np.take_along_axis(idx, np.argsort(np.take_along_axis(var, idx, axis = 1), axis = 1, kind = 'stable'), axis = 1)
        var_k[b], R[b] = np.take_along_axis(var, K[b], axis = 1), np.take_along_axis(mean, K[b], axis = 1)
    w = 1 / (var_k + 0.05)
    R[w == 0] = 0
    mu = Lz.sum(axis = 1) / np.maximum(Oi.sum(axis = 1), 1)
    Z, P = np.where(O, L, mu[:, None]), np.repeat(mu[:, None], m, axis = 1)
    ww = w[..., None] * np.where(O[K], 1.0, 0.25)  # an imputed partner counts, but less than a measured one
    den = ww.sum(axis = 1)
    has, den, buf = den > 0, np.maximum(den, 1e-12), np.empty_like(ww)
    for _ in range(iters):
        np.take(Z, K, axis = 0, out = buf)
        buf += R[..., None]
        buf *= ww
        P = np.where(has, buf.sum(axis = 1) / den, mu[:, None])
        Z = np.where(O, L, P)
    return P


def impute_biosynthetic(df: pd.DataFrame, # glycans as rows, samples as columns; NaN or 0 marks a missing value
                        glycans: list[str] | None = None, # glycan of each row (IUPAC-condensed or composition), to give every sample its own activity per biosynthetic step
                        mnar: bool = True, # treat non-detections as censored where the data say missingness is intensity-dependent: they inform each glycan's level, and imputations are pulled towards the detection limit
                        draw: bool = False, # add a random draw of the held-out prediction error to every imputed value, so imputed replicates keep the spread of measured ones (for rhythm tests that weigh each timepoint by its standard error)
                        random_state: int | np.random.Generator | None = None, # seeds the noise of draw (None: seed 0); the model fit itself is always seeded with 0
                        unmeasured: np.ndarray | None = None # boolean mask in the shape of df of cells that were never measured (e.g., a glycosite not covered in a sample): imputed, but not read as non-detections
                        ) -> pd.DataFrame: # dataframe with every missing value imputed
    "Imputes missing glycomics values with a low-rank model whose glycan loadings include each glycan's count of every biosynthetic step, stacked with stable-ratio partner glycans; non-detections are censored observations of a fitted selection model, which sets each glycan's level together with its measured values and gives glycans detected at most once their posterior mean"
    X = df.to_numpy(dtype = float)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        L = np.log2(X)
    M = ~np.isfinite(L)
    n, m = L.shape
    if not M.any():
        return df.copy()
    if M.all():
        warnings.warn("impute_biosynthetic got no observed value to impute from; the input is returned unchanged.")
        return df.copy()
    # Held-out cells, ties between partner glycans, and the noise of draw are taken by position, so everything below runs in the order of the labels (copies of a glycan
    # by their shares of the samples): in the order given, listing the same samples differently moved imputations by up to 3.7 log2 on the bundled datasets
    labels, share, cols = list(df.index if glycans is None else glycans), np.where(M, 0, X), np.argsort([str(c) for c in df.columns], kind = 'stable')
    share = np.round(share / np.maximum(share.sum(axis = 0), 1e-300), 9)  # equal shares stay equal whatever the rounding error of the sums
    order = np.ix_(np.lexsort((*share[:, cols].T, [str(g) for g in labels])), cols)
    X, L, M = (np.ascontiguousarray(a[order]) for a in (X, L, M))
    L[M] = np.nan
    Mi = M & ~np.asarray(unmeasured, dtype = bool)[order] if unmeasured is not None else M  # the non-detections; a cell never measured says nothing about abundance
    # Each sample is fitted as percent of its measured total and imputed in its own units: the fit is not exactly equivariant to a sample's scale (its starting
    # values), so a sample with more material loaded moved every imputation (7x on one sample of human_ovarian_O_PMC4468167: median 0.39 log2, up to 2.9)
    with np.errstate(divide = 'ignore'):
        off = np.log2(np.where(M, 0, X).sum(axis = 0) / 100)
    off = np.where(np.isfinite(off), off, np.median(off[np.isfinite(off)]))  # a sample without any measured value takes a typical scale
    L -= off
    F = np.zeros((n, 0))
    if glycans is not None:
        from glycowork.motif.processing import canonicalize_iupac, canonicalize_composition, is_composition
        from glycowork.motif.graph import glycan_to_nxGraph
        rows = []
        try:
            for g in (labels[i] for i in order[0].ravel()):
                if is_composition(g):
                    rows.append(canonicalize_composition(g))
                    continue
                lab = glycan_to_nxGraph(canonicalize_iupac(g)).nodes(data = 'string_labels')
                lab = [lab[i] for i in range(len(lab))]
                # each non-root residue is one biosynthetic step: counted as its monosaccharide and as monosaccharide plus linkage, the edge labels of the biosynthetic network
                rows.append(Counter(lab[:-1:2] + [f'{lab[i]}({lab[i + 1]})' for i in range(0, len(lab) - 1, 2)]))
            F = pd.DataFrame(rows).fillna(0).to_numpy(dtype = float)
        except Exception:
            pass  # rows that are not glycans (motifs, glycoforms with protein IDs) are imputed without biosynthetic step loadings
        F = F[:, F.std(axis = 0) > 0]
        F = F - F.mean(axis = 0)
    rng = np.random.default_rng(0)
    # two held-out sets of observed cells pick the model and the stacking weight, and calibrate the prediction error
    obs, folds = np.argwhere(~M), []
    for _ in range(2):
        C = np.zeros_like(M)
        idx = obs[rng.choice(len(obs), max(1, len(obs) // 10), replace = False)]
        C[idx[:, 0], idx[:, 1]] = True
        C[(M | C).all(axis = 1)] = False
        folds.append(C)
    truth = np.concatenate([L[C] for C in folds])
    lmin = np.nanmin(np.where(M, np.inf, L), axis = 0)
    lmin = np.where(np.isfinite(lmin), lmin, np.nanmin(L))
    prior, cnt = None, (~M).sum(axis = 1)
    if mnar and Mi.any():
        # Glycan levels with censoring (Oct 2026): fitted on observed cells only, a glycan seen in one sample took that one value as its level, and one
        # never seen took the default 0, i.e. about 1% of the sample (on GlycoForge simulations 4% of the missing cells, but 71% of the squared error)
        seen = cnt > 0
        R0 = _factor_fit(L[seen], (~M[seen]).astype(float), np.zeros((seen.sum(), 0)), 0, 1)
        b0, sw = R0[0] - R0[0].mean(), max(float(np.nanstd((L[seen] - R0)[~M[seen]])), 0.1)
        grid_mu, t, post, missed = _censored_levels(L, Mi, b0, sw, lmin, rng)
        # each glycan's level as its non-detections alone place it, a Gaussian prior on the intercept, so the factor model weighs them against its measured values;
        # a glycan detected everywhere keeps its plain fit
        wts = np.exp(missed - missed.max(axis = 1, keepdims = True))
        wts /= wts.sum(axis = 1, keepdims = True)
        pm = wts @ grid_mu
        prior = (pm, np.where(Mi.any(axis = 1), sw ** 2 / np.maximum(wts @ grid_mu ** 2 - pm ** 2, 1e-4), 0.0))
    grid = [(r, beta) for r in (0, 1, 2, 4) for beta in ((1, 10) if F.shape[1] else (1,))]
    if truth.size:
        # the folds only choose the model, which fits stopped at 1e-3 choose alike, so only the chosen model's folds are fitted to convergence, for the stacking weight and the error:
        # on 38 bundled glycomics datasets this took 40 to 24 s, with the imputations of 37 unchanged and the 38th within 2e-7 log2
        fold_fit = lambda g, tol: np.concatenate([_factor_fit(L, (~(M | C)).astype(float), F, *g, tol = tol, prior = prior)[C] for C in folds])
        cv = {g: fold_fit(g, 1e-3) for g in grid}
        best = min(grid, key = lambda g: np.mean((cv[g] - truth) ** 2))
        cv[best] = fold_fit(best, 1e-6)
        partner = np.concatenate([_partner_fit(L, ~(M | C))[C] for C in folds])
        weights = np.linspace(0, 1, 21)
        err = [np.mean((w * cv[best] + (1 - w) * partner - truth) ** 2) for w in weights]
        w, sigma = weights[int(np.argmin(err))], np.sqrt(min(err))
    else:  # no cell can be held out without emptying its glycan (e.g., a single sample): the smallest factor model, with the spread of the observed values as its error
        best, w, sigma = grid[0], 1.0, np.nanstd(L)
    R = w * _factor_fit(L, (~M).astype(float), F, *best, prior = prior) + (1 - w) * _partner_fit(L, ~M)
    if mnar and Mi.any():
        R = np.where(Mi, _censored_mean(R, lmin, _detection_fit(L, Mi, R, sigma, lmin), sigma), R)  # a cell never measured was not missed, so it keeps its unconditional prediction
        # a glycan detected at most once has no spread of its own to fit, so its cells are the posterior mean of E[y | missed] over its level, given all its cells
        few = cnt <= 1
        if few.any():
            wf = np.exp(post[few] - post[few].max(axis = 1, keepdims = True))
            R[few] = np.where(Mi[few], (wf / wf.sum(axis = 1, keepdims = True)) @ _censored_mean(grid_mu[:, None] + b0, lmin, t[2:], sw), R[few])
    if draw:
        # a conditional mean carries none of a measurement's noise, so a timepoint with imputed replicates would get a too-small standard error and too much weight in a rhythm test
        R = R + np.random.default_rng(0 if random_state is None else random_state).normal(0, sigma, R.shape)
    out = np.empty_like(X)
    out[order] = np.where(M, np.exp2(R + off), X)
    return pd.DataFrame(out, index = df.index, columns = df.columns)


def impute_and_normalize(df_in: pd.DataFrame, # dataframe with glycan sequences in first col and abundances in subsequent cols
                         groups: list[list[str]], # nested list of column name lists, one list per group
                         impute: bool = True,  # replaces zeroes with predictions from impute_biosynthetic
                         min_samples: float = 0.1,  # fraction (0-1) of samples that need non-zero values for glycan to be kept
                         protect: pd.DataFrame | None = None,  # boolean frame in the shape/order of the abundance block, marking cells that were never measured and must stay NaN
                         circadian: bool = False,  # data for a rhythm test: every imputed value gets a draw of the prediction error, so imputed replicates keep the spread of measured ones
                         random_state: int | np.random.Generator | None = None, # optional random state for reproducibility
                         return_masks: bool = False # also return which cells got the floor of a group without any detection, and which were detected
                         ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # normalized dataframe in same style as input (with return_masks: and the floored and detected masks, samples as columns)
    "discards rows with too many missings, imputes the rest, and normalizes"
    if not 0 <= min_samples <= 1:
        raise ValueError(
            f"min_samples is a fraction between 0 and 1 (e.g., 0.1 for 10% of samples), got {min_samples}.")
    df = df_in.copy()
    if min_samples:
        min_count = max(np.floor((df.shape[1] - 1) * min_samples), 1)
        mask = (df.iloc[:, 1:].fillna(0) != 0).sum(axis = 1) >= min_count  # a missing cell is no detection; counted as one, an all-NaN row passed and was imputed from nothing
        df = df[mask].reset_index(drop = True)
        if protect is not None:
            protect = protect[mask.values].reset_index(drop = True)
    colname = df.columns[0]
    glycans = df[colname]
    df = df.iloc[:, 1:]
    df = df.astype(float).copy()  # a deep copy consolidates the one-block-per-column frame pandas 3 reads a csv into, which every frame-wide operation below would otherwise loop over
    if protect is not None:
        protect = protect.set_axis(df.index).set_axis(df.columns, axis = 1).astype(bool)
        df = df.mask(
            protect)  # a cell that was never measured is not a zero; NaN keeps it out of floors, imputation targets, column totals, and geometric means
    floor = 1e-7 if len(groups) == 2 else 1e-5
    detected = df.fillna(0) > 0
    floored = pd.DataFrame(False, index = df.index, columns = df.columns)
    for group in groups:
        group_data = df[group]
        all_zero_mask = (group_data.fillna(0) == 0).all(axis = 1) & group_data.notna().any(
            axis = 1)  # only a group that was measured as all-zero earns a floor, not one that was never measured
        if all_zero_mask.any():  # an empty selection changes nothing, but assigning to it still costs a column-by-column pass
            floored.loc[all_zero_mask, group] = df.loc[all_zero_mask, group].notna()  # the floor itself is set below, as a share of each sample
    old_cols = df.columns if isinstance(colname, int) else []
    if len(old_cols):
        df.columns, floored.columns = df.columns.astype(str), df.columns.astype(str)
    if impute:
        # floored cells go in as missing, since a 1e-7 floor read as a measurement is an extreme outlier on the log scale, and come back as the floor
        df = df.mask(floored).replace(0, np.nan)
        df = impute_biosynthetic(df, glycans = glycans.tolist(), draw = circadian, random_state = random_state,
                                 unmeasured = None if protect is None else protect.to_numpy())
        if protect is not None:
            df = df.mask(
                protect)  # re-blank afterwards; these cells still steer the iterative fit, which is the residual approximation of this approach
    # the floor is a share of its sample, as in data given in percent; added in raw units, it moved with how much material a sample had
    df = df.mask(floored, df.mask(floored).sum() * (floor / 100), axis = 1)
    df = (df / df.sum(
        axis = 0)) * 100  # pandas sums skip NaN, so an unmeasured cell no longer inflates its sample's total
    if len(old_cols) > 0:
        df.columns = old_cols
    df.insert(loc = 0, column = colname, value = glycans)
    if return_masks:
        return df, floored.set_axis(df.columns[1:], axis = 1), detected.set_axis(df.columns[1:], axis = 1)
    return df


def variance_based_filtering(df: pd.DataFrame, # dataframe with glycans as index and samples in columns
                             min_feature_variance: float = 0.02 # minimum variance to include a feature
                             ) -> tuple[pd.DataFrame, pd.DataFrame]: # (filtered df with variance > min, discarded df with variance <= min)
    "Variance-based filtering of features"
    keep = df.var(axis = 1) > min_feature_variance  # a NaN variance is False in both directions, so the two frames have to partition on one mask or the feature disappears from the output altogether
    return df.loc[keep], df.loc[~keep]


class JTKTest:
    def __init__(self, timepoints: int, periods: int | list[int], interval: int = 1, replicates: int = 1):
        periods = [periods] if np.isscalar(periods) else list(periods)  # a single period, as get_cosinor takes it, was iterated as an int
        self.group_sizes = np.full(timepoints, replicates)
        self.n = self.group_sizes.sum()
        squared_sizes = np.square(self.group_sizes)
        self.max_stat = (self.n**2 - squared_sizes.sum()) * 0.5 if self.n > 0 else 0
        self.interval = interval
        self.periods = periods  # Keep original periods
        self.variance = (self.n**2 * (2 * self.n + 3) - (squared_sizes * (2 * self.group_sizes + 3)).sum()) / 72
        self.waveforms = self._generate_reference_waveforms(timepoints)
        # The (period, phase) pairs test() scores, in its order, with their waveforms stacked so that one product scores them all
        self._candidates = [(period, phase) for period in self.periods for phase in range(len(self.waveforms[period])) if not (
                phase > 0 and (period + (phase * self.interval) in self.periods or period - (phase * self.interval) in self.periods))]
        self._candidate_waveforms = np.array([self.waveforms[period][phase] for period, phase in self._candidates])
        signed = self._candidate_waveforms * np.sign(self._candidate_waveforms[np.arange(len(self._candidates)), (self._candidate_waveforms != 0).argmax(axis = 1)])[:, None]
        self.n_tests = max(len(np.unique(signed[signed.any(axis = 1)], axis = 0)), 1)  # distinct waveforms, a waveform and its mirror image being one two-sided test, which the best p-value is corrected for

    def _generate_reference_waveforms(self, timepoints: int) -> dict[int, list[np.ndarray]]:
        timerange = np.arange(timepoints) * self.interval
        waveforms = {}
        for period in self.periods:
            theta = 2 * np.pi * timerange / period
            waveforms[period] = [
                self._generate_phase_waveform(theta + 2 * np.pi * j * self.interval / period)
                for j in range(timepoints)
            ]
        return waveforms

    def _generate_phase_waveform(self, theta: np.ndarray) -> np.ndarray:
        cos_r = np.repeat(_average_ranks(np.cos(theta)), self.group_sizes[0])
        matrix = np.sign(np.subtract.outer(cos_r, cos_r))
        return matrix[np.tril_indices(len(cos_r), k = -1)]

    def test(self, values: np.ndarray) -> tuple[float, int, int, float]:
        signs = np.sign(np.subtract.outer(values, values))[np.tril_indices(len(values), k = -1)]
        best_stats = (1.0, self.periods[0], 0, 0)
        # Signs and waveforms are all -1, 0, or 1, so every S is an exact integer whatever the summation order, and scoring all candidates in one product and one cdf call gives the per-candidate values bit for bit
        S_all = self._candidate_waveforms @ signs
        scored = np.flatnonzero(S_all != 0)
        p_all = 2 * ndtr((-((np.abs(S_all[scored]) + self.max_stat) / 2 - 0.5) + self.max_stat/2) / np.sqrt(self.variance))
        if (p_all < best_stats[0]).any():
            # The first candidate reaching the minimum, as the strict < of a sequential scan keeps
            j = np.argmin(np.where(p_all < best_stats[0], p_all, np.inf))
            (period, phase), S = self._candidates[scored[j]], S_all[scored[j]]
            # The reference waveform is shifted backwards, and |S| makes an antiphase match score identically, so the reported lag has to be un-mirrored and offset by half a period when S is negative
            best_stats = (min(p_all[j] * self.n_tests, 1.0), period,
                          (period - phase * self.interval - (0 if S > 0 else period / 2)) % period,
                          S / self.max_stat)
        return best_stats


def _bf_prior_b(n: int, # sample size
                method: str, # method for choice of 'b': "JAB", "min", "robust", "balanced"
                upper: float # upper limit for range of realistic effect sizes
                ) -> float: # fraction b of the sample that informs the prior of Jeffreys' approximate Bayes factor
    "Chooses b for get_BF and get_alphaN"
    if method == "balanced":
        return max(2 / n, min(0.5, np.sqrt(np.pi / n) * erf(upper * np.sqrt(n) / 2)))  # the integral of exp(-n * x^2 / 4) from 0 to upper
    method_dict = {"JAB": lambda n: 1 / n, "min": lambda n: 2 / n, "robust": lambda n: max(2 / n, 1 / np.sqrt(n))}
    if method not in method_dict:
        raise ValueError(f"'{method}' is not a valid method; choose from 'JAB', 'min', 'robust', or 'balanced'.")
    return method_dict[method](n)


def get_BF(n: int, # sample size
           p: float, # p-value
           z: bool = False, # True if p-value from z-statistic, False if t-statistic
           method: str = "robust", # method for choice of 'b': "JAB", "min", "robust", "balanced"
           upper: float = 10 # upper limit for range of realistic effect sizes
           ) -> float: # Bayes factor in favor of H1
    "Transforms a p-value into Jeffreys' approximate Bayes factor (BF)"
    b = _bf_prior_b(n, method, upper)
    t_statistic = -ndtri(p / 2) if z else -stdtrit(n - 2, p / 2)
    return np.exp(0.5 * t_statistic ** 2) * np.sqrt(b)


def get_alphaN(n: int, # sample size
               BF: float = 3, # Bayes factor you would like to match
               method: str = "robust", # method for choice of 'b': "JAB", "min", "robust", "balanced"
               upper: float = 10, # upper limit for range of realistic effect sizes
               verbose: bool = False # whether to print the adjusted alpha
               ) -> float: # alpha level required to achieve desired evidence
    "Set the alpha level based on sample size via Bayesian-Adaptive Alpha Adjustment"
    alpha = 1 - chdtr(1, max(2 * np.log(BF / np.sqrt(_bf_prior_b(n, method, upper))), 0))
    if verbose:
        print(f"You're working with an alpha of {alpha} that has been adjusted for your sample size of {n}.")
    return alpha


def pi0_tst(p_values: np.ndarray, # array of p-values
            alpha: float = 0.05 # significance threshold for testing
            ) -> float: # estimate of π0, proportion of true null hypotheses
    "estimate the proportion of true null hypotheses in a set of p-values"
    n = len(p_values)
    if not n:
        return 1.0  # an empty family has nothing to reject, so no signal is the only defensible estimate
    # The BH procedure at level alpha / (1 + alpha) counts the rejections; ranking ties by their average rank instead of their position rejected fewer of a tied block (permutation, exact or rounded p-values)
    return (n - _bh(np.sort(p_values), alpha / (1 + alpha))[0].sum()) / n


def TST_grouped_benjamini_hochberg(identifiers_grouped: dict[str, list], # dictionary of group : list of glycans
                                   p_values_grouped: dict[str, list[float]], # dictionary of group : list of p-values
                                   alpha: float # significance threshold for testing
                                   ) -> tuple[dict[str, float], dict[str, bool]]: # (glycan:corrected p-value dict, glycan:significant dict)
    "perform the two-stage adaptive Benjamini-Hochberg procedure for multiple testing correction"
    # Initialize results
    adjusted_p_values = {}
    significance_dict = {}
    for group, group_p_values in p_values_grouped.items():
        group_p_values = np.array(group_p_values, dtype = float)
        if not len(group_p_values):
            continue
        # Estimate π0 for the group within the Two-Stage method
        pi0_estimate = pi0_tst(group_p_values[~np.isnan(group_p_values)], alpha = alpha)
        # π0 = 1 just means stage 1 found no signal in this family; standard TST then falls back to ordinary within-group BH, instead of discarding the whole family, which silently wipes out sparse-signal conditions
        # The π0 weight (π0 at least 0.3) goes into the BH q-values, as bh_adjust's two-stage step does, so the corrected p-value says what is significant; as in
        # correct_multiple_testing it never falls below the raw p-value. An untestable feature (NaN p-value) stays NaN instead of turning its whole family NaN
        group_adjusted_p_values = np.maximum(np.minimum(bh_adjust(group_p_values, alpha, two_stage = False) * max(pi0_estimate, 0.3), 1), group_p_values)
        for identifier, corrected_pval in zip(identifiers_grouped[group], group_adjusted_p_values):
            adjusted_p_values[identifier] = corrected_pval
            significance_dict[identifier] = bool(corrected_pval < alpha)
    return adjusted_p_values, significance_dict


def compare_inter_vs_intra_group(cohort_b: pd.DataFrame, # dataframe of glycans as rows and samples as columns of case samples
                                 cohort_a: pd.DataFrame, # dataframe of glycans as rows and samples as columns of control samples
                                 glycans: list[str], # list of glycans in IUPAC-condensed nomenclature
                                 grouped_glycans: dict[str, list[str]], # dictionary of type group : glycans
                                 paired: bool = False # whether samples are paired (e.g. tumor & tumor-adjacent tissue)
                                 ) -> tuple[float, float]: # (intra-group correlation, inter-group correlation)
    "estimates intra- and inter-group correlation of a given grouping of glycans via a two-way variance decomposition"
    # With no features or no samples left there is no variance to decompose, and every mean below would reduce over an empty axis
    if not len(glycans) or not cohort_b.shape[0] or not cohort_b.shape[1]:
        return (0.0, 0.0)
    reverse_lookup = {k: v for v, l in grouped_glycans.items() for k in l}
    if paired:
        Y = np.log2(abs((cohort_b.values + 1e-8) / (cohort_a.values + 1e-8)))
    else:
        Y = np.log2(abs((cohort_b.values + 1e-8) / (np.mean(cohort_a, axis = 1).values[:, np.newaxis] + 1e-8)))
    # Every glycan is observed in every sample, so the glycans-nested-in-families components are the classic ANOVA contrasts, which need no iterative fit and do not leave the family, glycan, and residual terms confounded
    codes = pd.factorize(np.asarray([reverse_lookup[g] for g in glycans], dtype = object))[0]
    G, S = Y.shape
    K = codes.max() + 1 if G else 1
    row_mean, col_mean, grand = Y.mean(axis = 1), Y.mean(axis = 0), Y.mean()
    counts = np.bincount(codes, minlength = K)
    fam_mean = np.array([row_mean[codes == k].mean() for k in range(K)])
    ms_resid = ((Y - row_mean[:, None] - col_mean[None, :] + grand) ** 2).sum() / max((G - 1) * (S - 1), 1)
    ms_within = S * ((row_mean - fam_mean[codes]) ** 2).sum() / max(G - K, 1)
    var_glycans_within_group = max((ms_within - ms_resid) / S, 0.0)
    # A grouping earns its own pi0 estimate when membership explains variance, so the criterion is the between-family component, expected over the nested within-family term rather than over the residual
    ms_family = S * (counts * (fam_mean - grand) ** 2).sum() / max(K - 1, 1)
    n0 = (G - (counts ** 2).sum() / G) / max(K - 1, 1) if G else 1.0
    var_between_families = max((ms_family - ms_within) / max(S * n0, 1e-12), 0.0)
    # Sample and residual variance are identical for every candidate grouping, so the shares that discriminate between them are the glycan-level ones
    total_var = var_between_families + var_glycans_within_group
    return (var_between_families / total_var, var_glycans_within_group / total_var) if total_var else (0.0, 0.0)


def replace_outliers_winsorization(df: pd.DataFrame, # features as rows, all but possibly first column numerical
                                   cap_side: str = 'both', # which side(s) to cap outliers on: 'both', 'lower', or 'upper'
                                   relative: bool | np.ndarray = False # rank each value as a share of its sample (column) total, for abundances that are normalized afterwards; a boolean row mask sums only those rows
                                   ) -> pd.DataFrame: # dataframe with outliers replaced by Winsorization
    "Replaces outlier values using Winsorization"
    if cap_side not in ('both', 'lower', 'upper'):
        raise ValueError("cap_side must be 'both', 'lower', or 'upper'")
    num = df.set_axis(range(df.shape[1]), axis = 1).select_dtypes('number')  # positional labels, so the numeric columns can be written back by position below
    V = num.to_numpy(float)
    # Raw abundances also carry how much material a sample had; ranked as they are, a sample with more of everything was capped on every glycan, and the
    # percent normalization afterwards could not undo it. As shares, a value is capped only when it is extreme within its sample, so scaling a sample changes nothing
    rel = np.asarray(relative)
    totals = np.nansum(V[rel] if rel.ndim else V, axis = 0) if rel.ndim or relative else np.ones(V.shape[1])
    totals = np.where(totals > 0, totals, 1.0)
    V = V / totals
    n = V.shape[1]
    nan_mask = np.isnan(V) | (V == 0)  # a zero is a missing value: ranked as a measurement, it would be capped up to the k-th smallest one and so imputed before any imputer sees it
    # NaNs are pushed to +inf so they sort to the back, which leaves the k-th slot as the k-th real order statistic; the upper rank still has to be counted from the observed count per row, not from n
    obs = n - nan_mask.sum(axis = 1)
    V = np.where(nan_mask, np.inf, V)
    # Limits set to match typical IQR outlier detection
    kk = np.minimum(np.floor(np.maximum(0.05, 1 / np.maximum(obs, 1)) * obs).astype(int), np.maximum((obs - 3) // 2, 0))
    S = np.sort(V, axis = 1)
    rows = np.arange(V.shape[0])
    lower = S[rows, kk][:, None] if cap_side in ('both', 'lower') else -np.inf
    upper = S[rows, np.maximum(obs - 1 - kk, 0)][:, None] if cap_side in ('both', 'upper') else np.inf
    out = np.where(nan_mask, num.to_numpy(float), np.clip(V, lower, upper) * totals)  # missing cells come back as they went in, NaN or zero; the others in their sample's units
    res = df.copy()
    res.isetitem(num.columns.tolist(), out)  # replaces the columns like res[cols] = out did, but as one block instead of one assignment per column, which dominated on wide cohorts
    return res


def hotellings_t2(group1: np.ndarray, # comparison group containing numerical data
                  group2: np.ndarray, # comparison group containing numerical data
                  paired: bool = False # whether samples are paired (e.g. tumor & tumor-adjacent tissue)
                  ) -> tuple[float, float]: # (F statistic, p-value)
    "Hotelling's T^2 test (the t-test for multivariate comparisons)"
    if paired:
        assert group1.shape == group2.shape, "For paired samples, the size of group1 and group2 should be the same"
        group1 = group1 - group2  # one-sample test of mean difference vs zero
        group2 = None
        # Calculate the means and covariances of each group
    n1, p = group1.shape
    mean1 = np.mean(group1, axis = 0)
    cov1 = np.atleast_2d(np.cov(group1,
                                rowvar = False))  # np.cov returns a 0-d array for a single variable, which breaks the ridge below
    if group2 is not None:  # two-sample case
        n2, _ = group2.shape
        diff = mean1 - np.mean(group2, axis = 0)
        cov2 = np.atleast_2d(np.cov(group2, rowvar = False))
        denom = n1 + n2 - 2
        pooled_cov = cov1 if denom < 1 else ((n1 - 1) * cov1 + (n2 - 1) * cov2) / denom
        scale, df2 = (n1 * n2) / (n1 + n2), n1 + n2 - p - 1
    else:  # one-sample case (incl. paired)
        diff = mean1
        denom, pooled_cov = n1 - 1, cov1
        scale, df2 = n1, n1 - p
    pooled_cov += np.eye(p) * 1e-6
    # Calculate the Hotelling's T^2 statistic and convert to F
    T2 = scale * diff @ np.linalg.pinv(pooled_cov) @ diff.T
    F = 0 if denom < 1 or df2 < 1 else T2 * df2 / (denom * p)
    if F == 0:
        return F, 1.0
    p_value = fdtrc(p, df2, F)  # what f.sf(F, p, df2) evaluates, without its ~35 us of argument handling per call in the per-parent loops
    return F, p_value


def manova_wilks(balances: np.ndarray, # log-ratios x samples, without NaN
                 groups: np.ndarray | list, # group label of each sample, in column order
                 covariates: pd.DataFrame | pd.Series | dict | None = None, # per-sample nuisance variables indexed by sample name, as in _covariate_fit
                 samples: list | None = None, # sample names in column order, needed with covariates or factor
                 factor: np.ndarray | list | None = None # labels of a second factor crossed with the groups, in column order: the test is then of their interaction, given both main effects
                 ) -> tuple[float, float]: # (F statistic, p-value); NaN where the log-ratios do not fit in the smallest group (cell, with factor) or the residual df, or a cell has no sample
    "One-way MANOVA by Wilks' lambda with Rao's F, given covariates if any, which on two groups is Hotelling's T^2 test; with factor, the test of the groups-by-factor interaction"
    garr = np.asarray(groups)
    levels, keys = np.unique(garr), garr
    p, h, dfe, within, whole = len(balances), len(levels) - 1, balances.shape[1] - len(levels), balances, balances
    if p and h and factor is not None:
        # the interaction: the residuals of the additive model of groups, factor and covariates, against those of one mean per cell given the covariates
        farr = np.asarray(factor)
        cells, keys = np.unique(np.char.add(np.char.add(garr.astype(str), '\x00'), farr.astype(str)), return_inverse = True)
        if len(cells) < len(levels) * len(np.unique(farr)):  # a missing cell leaves fewer interaction df than (k - 1)(m - 1), and the factor may repeat the groups: no test
            return np.nan, np.nan
        h *= len(np.unique(farr)) - 1
        within, _, dfs, _, _, _ = _covariate_fit(balances, garr, covariates, samples, factor = farr)
        additive = (pd.DataFrame(index = list(samples)) if covariates is None else covariates if isinstance(covariates, pd.DataFrame) else pd.Series(covariates).to_frame()).reindex(list(samples))
        additive['\x00factor'] = farr.astype(str)
        whole, dfe = _covariate_fit(balances, garr, additive, samples)[0], dfs[0]
    elif p and h and covariates is not None:
        # the groups given the covariates: the residuals of the covariates alone, against those of groups and covariates
        within, _, dfs, _, _, _ = _covariate_fit(balances, garr, covariates, samples)
        whole, dfe = _covariate_fit(balances, np.zeros(len(garr)), covariates, samples)[0], dfs[0]
    if not h or not np.isfinite(dfe) or not 0 < p < min(dfe, *[(keys == g).sum() for g in np.unique(keys)]):
        return np.nan, np.nan
    res = np.hstack([within[:, keys == g] - within[:, keys == g].mean(axis = 1, keepdims = True) for g in np.unique(keys)])
    tot = whole - whole.mean(axis = 1, keepdims = True) if factor is None else np.hstack([whole[:, garr == g] - whole[:, garr == g].mean(axis = 1, keepdims = True) for g in levels])
    ridge = np.eye(p) * 1e-6 * dfe  # the ridge of hotellings_t2, for nearly collinear balances
    lam = np.exp(np.linalg.slogdet(res @ res.T + ridge)[1] - np.linalg.slogdet(tot @ tot.T + ridge)[1])
    s = np.sqrt((p ** 2 * h ** 2 - 4) / (p ** 2 + h ** 2 - 5)) if p ** 2 + h ** 2 > 5 else 1.0
    df1, df2 = p * h, s * (dfe - (p - h + 1) / 2) - (p * h - 2) / 2
    F = max((lam ** (-1 / s) - 1) * df2 / df1, 0.0)  # lambda rounds a hair above 1 when the group means coincide
    return F, fdtrc(df1, df2, F)


def manova_design(balances: np.ndarray, # log-ratios x samples, without NaN
                  X: np.ndarray, # the design's rows of these samples (design['X'] from _design_matrix)
                  hypothesis: tuple, # (cols, L, label) from _hypothesis
                  smallest: int, # the fewest of these samples (with blocks, of their subjects) in a cell the hypothesis compares
                  blocks: np.ndarray | None = None, # with a random intercept, the subject of each of these samples, as an integer
                  ratio: float = 0.0 # with blocks, the typical ratio of the variance between subjects to the one within them (the first value of _random_fit's 'pool')
                  ) -> tuple[float, float]: # (F statistic, p-value); NaN where the log-ratios do not fit in the smallest cell or the residual df, or the hypothesis cannot be estimated from these samples
    "Wilks' lambda with Rao's F for a linear hypothesis of the multivariate linear model, which is manova_wilks for groups, covariates and interactions: the residuals of the whole design against those plus the hypothesis, which for a term is what the model without it leaves over the model with it (on the levels these samples have, as anova() of nested lm fits), and otherwise its Wald form; with a random intercept, the hypothesis against the mixture of the residuals within and between subjects its estimates vary by, as in _random_fit"
    Y, X, (cols, L) = balances.T, np.asarray(X, dtype = float), (list(hypothesis[0]), np.atleast_2d(hypothesis[1]))
    p, Xc = len(balances), X[:, cols]
    if blocks is not None:
        st = _strata(X, blocks)
        W, T, b, _ = _strata_weights(X, st, hypothesis, ratio = ratio)
        if not len(W) or (b and not st['db']) or (b != 1 and not st['dw']):
            return np.nan, np.nan
        within, total = Y - st['means'](Y), Y - st['Qx'] @ (st['Qx'].T @ Y)
        within = within - st['Qw'] @ (st['Qw'].T @ within)
        parts = [(share * M / d, d) for share, M, d in ((1 - b, within.T @ within, st['dw']), (b, total.T @ total - within.T @ within, st['db'])) if share and d]
        E, h, H = sum(M for M, _ in parts), len(W), (W @ Y).T @ np.linalg.solve(T, W @ Y)
        dfe = np.trace(E) ** 2 / max(sum(np.trace(M) ** 2 / d for M, d in parts), 1e-300)
        E = E * dfe
    else:
        bf, _, rank, _ = np.linalg.lstsq(X, Y, rcond = None)
        E, dfe = (Y - X @ bf).T @ (Y - X @ bf), len(Y) - rank
        if ((np.abs(L) > 1e-12).sum(axis = 1) == 1).all() and np.allclose(np.abs(L).max(axis = 1), 1):
            red = [k for k in range(len(cols)) if not np.abs(L[:, k]).any()]
            (bc, _, rc, _), (br, _, rr, _) = [np.linalg.lstsq(Xc[:, c], Y, rcond = None) for c in (list(range(len(cols))), red)]
            Rc, Rr, h = Y - Xc @ bc, Y - Xc[:, red] @ br, rc - rr
            H = Rr.T @ Rr - Rc.T @ Rc
        else:
            sing, Vt = np.linalg.svd(Xc)[1:]
            rc = int((sing > 1e-10 * sing.max()).sum())
            if np.abs(L @ Vt[rc:].T).max(initial = 0) > 1e-8 * max(np.abs(L).max(), 1):
                return np.nan, np.nan
            LB, LV = L @ np.linalg.lstsq(Xc, Y, rcond = None)[0], L @ Vt[:rc].T / sing[:rc]
            H, h = LB.T @ np.linalg.solve(LV @ LV.T, LB), len(L)
    if not h or not 0 < p < min(dfe, smallest):
        return np.nan, np.nan
    ridge = np.eye(p) * 1e-6 * dfe  # the ridge of hotellings_t2, for nearly collinear balances
    lam = np.exp(np.linalg.slogdet(E + ridge)[1] - np.linalg.slogdet(E + H + ridge)[1])
    s = np.sqrt((p ** 2 * h ** 2 - 4) / (p ** 2 + h ** 2 - 5)) if p ** 2 + h ** 2 > 5 else 1.0
    df1, df2 = p * h, s * (dfe - (p - h + 1) / 2) - (p * h - 2) / 2
    F = max((lam ** (-1 / s) - 1) * df2 / df1, 0.0)
    return F, fdtrc(df1, df2, F)


def sequence_richness(counts: np.ndarray # array of counts per feature
                      ) -> int: # number of non-zero features
    "counts number of features with non-zero abundance"
    return (counts != 0).sum()


def shannon_diversity_index(counts: np.ndarray # array of counts
                            ) -> float: # Shannon diversity index value
    "calculates Shannon diversity index"
    total = counts.sum()
    if total == 0:
        warnings.warn("A sample has no non-zero abundances at all; its Shannon diversity is undefined and is reported as 0.")
        return 0.0
    return entr(counts / total / np.sum(counts / total)).sum()


def simpson_diversity_index(counts: np.ndarray # array of counts
                            ) -> float: # Simpson diversity index value
    "calculates Simpson diversity index"
    total = counts.sum()
    if total == 0:
        warnings.warn("A sample has no non-zero abundances at all; its Simpson diversity is undefined and is reported as 0.")
        return 0.0
    proportions = counts / total
    return 1 - np.sum(proportions ** 2)


def get_equivalence_test(row_a: np.ndarray, # array of control samples for one glycan/motif
                         row_b: np.ndarray, # array of case samples for one glycan/motif
                         paired: bool = False, # whether samples are paired or not (e.g., tumor & tumor-adjacent tissue from same patient)
                         scale_var: float = 0 # scale uncertainty of a sample's log-ratio, added to the variance of the standard error
                         ) -> float: # p-value for equivalence test
    "performs equivalence test (two one-sided t-tests) to test whether differences between group means are considered practically equivalent, for one feature or for a whole feature x sample frame"
    A, B = np.atleast_2d(np.asarray(row_a, dtype = float)), np.atleast_2d(np.asarray(row_b, dtype = float))
    na, nb = np.isfinite(A).sum(axis = 1), np.isfinite(B).sum(
        axis = 1)  # per-feature counts, so a structurally unmeasured sample drops out instead of turning the whole row into NaN
    # np.nanvar/np.nanmean copy their entire input via numpy's _replace_nan even when nothing is missing, so the plain versions, which are exact then, are used instead
    amean, avar = (np.mean, np.var) if na.min() == A.shape[1] else (np.nanmean, np.nanvar)
    bmean, bvar = (np.mean, np.var) if nb.min() == B.shape[1] else (np.nanmean, np.nanvar)
    pooled_std = np.sqrt(
        ((na - 1) * avar(A, axis = 1, ddof = 1) + (nb - 1) * bvar(B, axis = 1, ddof = 1)) / (na + nb - 2))
    delta = 0.2 * pooled_std
    if paired:
        assert A.shape[1] == B.shape[1], "For paired samples, the size of row_a and row_b should be the same"
        diff = A - B
        nd = np.isfinite(diff).sum(axis = 1)
        mdiff, se, dof = np.nanmean(diff, axis = 1), np.sqrt((np.nanvar(diff, axis = 1, ddof = 1) + 2 * scale_var) / nd), nd - 1  # a paired difference holds two log-ratios
    else:
        mdiff, se, dof = amean(A, axis = 1) - bmean(B, axis = 1), np.sqrt((pooled_std ** 2 + scale_var) * (1 / na + 1 / nb)), na + nb - 2
    # TOST: the equivalence p-value is the larger of the two one-sided t-tests against the -delta and +delta bounds
    se = np.maximum(se, 1e-300)
    p = np.maximum(stdtr(dof, -(mdiff + delta) / se), stdtr(dof, (mdiff - delta) / se))
    return p if np.ndim(row_a) > 1 else p[0]


@lru_cache(maxsize = 4096)
def _fisher_2xk(cells: tuple[tuple[int, int], ...] # (detected, group size) per group, sorted, so that equal tables share one entry
                ) -> float: # two-sided p-value: the probability of all tables with these margins no likelier than this one
    "Fisher's exact test of a 2 x k table (Freeman-Halton) in exact integer arithmetic. A table's probability is the product of its binomials over C(N, m), so tables are walked group by group and merged by partial product; where the largest and smallest possible rest of a partial table decide the outcome, Vandermonde's identity counts its completions at once (the bounds of the network algorithm)"
    m, N, k, obs = sum(x for x, _ in cells), sum(n for _, n in cells), len(cells), 1
    for x, n in cells:
        obs *= comb(n, x)
    # bounds[j][r]: largest and smallest product of the binomials of groups j onward with r detected among them
    bounds, rest = [None] * k + [{0: (1, 1)}], [0] * (k + 1)
    for j in range(k - 1, -1, -1):
        n, rest[j], bounds[j] = cells[j][1], rest[j + 1] + cells[j][1], {}
        for r, (hi, lo) in bounds[j + 1].items():
            for x in range(min(n, m - r) + 1):
                c, old = comb(n, x), bounds[j].get(r + x)
                bounds[j][r + x] = (hi * c, lo * c) if old is None else (max(old[0], hi * c), min(old[1], lo * c))
    states, total, visits = {(0, 1): 1}, 0, 0
    for j, (_, n) in enumerate(cells):
        following = {}
        for (s, p), c in states.items():
            for x in range(min(n, m - s) + 1):
                bound = bounds[j + 1].get(m - s - x)
                if bound is None:
                    continue
                q, visits = p * comb(n, x), visits + 1
                if q * bound[0] <= obs:
                    total += c * q * comb(rest[j + 1], m - s - x)
                elif q * bound[1] <= obs:
                    following[(s + x, q)] = following.get((s + x, q), 0) + c
        states = following
        if visits > 200000:  # large tables of many groups with mid-range margins: about 0.2 s of walking so far, and no end in sight
            from scipy.stats import fisher_exact, MonteCarloMethod
            return float(fisher_exact(np.array([[x for x, _ in cells], [n - x for x, n in cells]]), method = MonteCarloMethod(rng = np.random.default_rng(0))).pvalue)
    return total / comb(N, m)


def detection_test(detected: np.ndarray, # booleans, features as rows and samples as columns
                   groups: list[list[int]], # column positions of each group
                   paired: bool = False, # two groups whose columns are paired by position
                   random_state: int | np.random.Generator | None = None # unused, since the tests are exact; kept so existing calls keep working
                   ) -> tuple[np.ndarray, np.ndarray]: # (p-value, effect size) per feature
    "Tests whether detection differs between groups: Fisher's exact test, or for paired samples the exact McNemar test on the discordant pairs; the effect size is Cohen's h of the detection rates (second group minus first), or Cramer's V beyond two groups"
    pvals, effects = [], []
    sizes = np.array([len(g) for g in groups])
    for row in np.asarray(detected, dtype = bool):
        counts = np.array([row[g].sum() for g in groups])
        if paired:
            a, b = row[groups[0]], row[groups[1]]
            n = int((a ^ b).sum())
            low = min(int((a & ~b).sum()), int((b & ~a).sum()))
            pvals.append(min(1.0, 2 * sum(comb(n, i) for i in range(low + 1)) / 2 ** n))
        else:
            pvals.append(_fisher_2xk(tuple(sorted(zip(counts.tolist(), sizes.tolist())))))
        rates, pooled = counts / sizes, counts.sum() / sizes.sum()
        effects.append(2 * np.arcsin(np.sqrt(rates[1])) - 2 * np.arcsin(np.sqrt(rates[0])) if len(groups) == 2 else
                       np.sqrt((sizes * (rates - pooled) ** 2).sum() / max(pooled * (1 - pooled), 1e-300) / sizes.sum()))
    return np.array(pvals, dtype = float), np.array(effects, dtype = float)


def censored_interaction_test(Y: np.ndarray, # log-ratio transformed values, features as rows and samples as columns; any value where undetected
                              detected: np.ndarray, # booleans, same layout
                              censor: np.ndarray, # the bound below which each undetected value lies (the lowest value detected in its sample), same layout
                              groups: np.ndarray | list, # group label of each sample, in column order
                              factor: np.ndarray | list # label of a second factor crossed with the groups, in column order
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: # (p-value, F statistic, Cohen's h effect) per feature
    "Tests the groups-by-factor interaction of features absent from a whole cell on the log-ratio scale of the others: each undetected value is censored below the lowest value detected in its sample, and the censored-normal likelihood of one mean per cell is held against that of the additive model of groups and factor, through the F distribution as exp(2 dlogL / n) - 1 = SSR ratio - 1, the F test itself without censoring (a cell without any detection leaves its mean unbounded below and adds nothing to the cell-means likelihood). A call also needs detection to differ beyond chance within the groups and within the levels (the larger p-value, an intersection-union test), the one-way detection test of an absent feature, so a glycan lost in one cell of three samples, like one lost in a group of three, is not called (p = 0.1); tests of detection alone (logistic, exact conditional) fit three detected cells and an empty one by the additive model in the limit and never call a glycan lost only in a double knockout. The effect size is the difference in differences of Cohen's h of the detection rates, (group 2 - group 1 at level 2) - (group 2 - group 1 at level 1), for two groups and two levels, else the largest such contrast between any two groups and levels"
    a, b = np.unique(np.asarray(groups), return_inverse = True)[1], np.unique(np.asarray(factor), return_inverse = True)[1]
    k, m, n = a.max() + 1, b.max() + 1, len(a)
    cell = a * m + b
    full = (cell[:, None] == np.arange(k * m)).astype(float)
    additive = np.hstack([np.ones((n, 1)), a[:, None] == np.arange(1, k), b[:, None] == np.arange(1, m)]).astype(float)
    h = (k - 1) * (m - 1)
    pairs = [(a1, a2, b1, b2) for a1 in range(k) for a2 in range(a1 + 1, k) for b1 in range(m) for b2 in range(b1 + 1, m)]
    pvals, fvals, effects, guards = [], [], [], []
    for y, d, c in zip(np.asarray(Y, dtype = float), np.asarray(detected, dtype = bool), np.asarray(censor, dtype = float)):
        # detection must also differ beyond chance across the levels within the groups, and across the groups within the levels: glycans present in some samples only (Neu5Gc, secretor status) empty a cell by chance,
        # even when their presence differs between groups, and the censored model reads that as a drop
        guards.append(max(_stratified_fisher([tuple(sorted((int(d[(by == s) & (other == j)].sum()), int(((by == s) & (other == j)).sum())) for j in range(no))) for s in range(nb)])
                          for by, other, nb, no in ((a, b, k, m), (b, a, m, k))))
        rate = np.array([d[cell == j].mean() for j in range(k * m)]).reshape(k, m)
        hh = 2 * np.arcsin(np.sqrt(rate))
        tetrads = [hh[a2, b2] - hh[a1, b2] - hh[a2, b1] + hh[a1, b1] for a1, a2, b1, b2 in pairs]
        effects.append(tetrads[0] if k == m == 2 else max(tetrads, key = abs))
        use = d | np.isfinite(c)
        # a cell without any detection gives its own mean no lower bound, so the cell-means model leaves it out of the likelihood (it contributes log 1); both fits return the negative log-likelihood
        dfr = use.sum() - k * m
        F = np.expm1(max(_censored_fit(additive, use, y, d, c) - _censored_fit(full, use & np.isin(cell, np.unique(cell[d])), y, d, c), 0.0) * 2 / use.sum()) * dfr / h
        pvals.append(float(fdtrc(h, dfr, F)) if dfr > 0 else np.nan)
        fvals.append(F)
    return np.maximum(np.array(pvals, dtype = float), guards), np.array(fvals, dtype = float), np.array(effects, dtype = float)


def _stratified_fisher(strata: list[tuple[tuple[int, int], ...]] # per stratum, (detected, samples) of each of its levels
                       ) -> float: # p-value
    "Fisher's exact test of detection within each stratum, the strata taken together by the product of their table probabilities (exact, as they are independent given their detections); a stratum that detected all or none of its samples has one table and drops out"
    strata = [t for t in strata if 0 < sum(x for x, _ in t) < sum(n for _, n in t)]
    if len(strata) < 2:
        return _fisher_2xk(tuple(sorted(strata[0]))) if strata else 1.0
    dist, obs, den = {1: 1}, 1, 1
    for t in strata:
        det, states = sum(x for x, _ in t), {(0, 1): 1}
        den *= comb(sum(n for _, n in t), det)
        for x0, n in t:
            if len(states) * (n + 1) * len(dist) > 200000:  # many large strata: Bonferroni over their own exact tests instead
                return min(1.0, len(strata) * min(_fisher_2xk(tuple(sorted(u))) for u in strata))
            obs, following = obs * comb(n, x0), {}
            for (r, q), c in states.items():
                for x in range(min(n, det - r) + 1):
                    following[(r + x, q * comb(n, x))] = following.get((r + x, q * comb(n, x)), 0) + c
            states = following
        merged = {}
        for (r, q), c in states.items():
            for v, e in dist.items() if r == det else ():
                merged[v * q] = merged.get(v * q, 0) + c * e
        dist = merged
    return sum(q * c for q, c in dist.items() if q <= obs) / den


def _censored_fit(D: np.ndarray, # design, samples x columns
                  keep: np.ndarray, # samples in the likelihood
                  y: np.ndarray, # values, any value where undetected
                  d: np.ndarray, # detected
                  c: np.ndarray # the bound below which each undetected value lies
                  ) -> float: # negative log-likelihood at the optimum
    "The censored-normal fit of one feature on a design: detected values by their density, undetected ones by the probability of lying below their bound"
    from scipy.optimize import minimize
    use = d | np.isfinite(c)
    v = np.where(d, y, c)
    lo, hi, sd0 = np.nanmin(v[use]) - 50, np.nanmax(v[use]) + 50, max(np.nanstd(v[use]), 0.1)
    D, yy, cc, dd = D[keep][:, D[keep].any(axis = 0)], y[keep], c[keep], d[keep]

    def nll(t):
        mu, ls = D @ t[:-1], t[-1]
        z, w = (yy - mu) / np.exp(ls), np.where(dd, 0.0, cc - mu) / np.exp(ls)
        lcdf = log_ndtr(w)
        lam = np.where(dd, 0.0, np.exp(-w ** 2 / 2 - _log_sqrt_2pi - lcdf))
        dmu = np.where(dd, z, -lam) / np.exp(ls)
        return -(np.where(dd, -z ** 2 / 2 - _log_sqrt_2pi - ls, lcdf).sum()), -np.append(D.T @ dmu, np.where(dd, z ** 2 - 1, -lam * w).sum())

    beta = np.linalg.lstsq(D, np.where(dd, yy, cc), rcond = None)[0]
    return minimize(nll, np.append(beta, np.log(sd0)), jac = True, method = 'L-BFGS-B', bounds = [(lo, hi)] * D.shape[1] + [(-10, 5)]).fun


def censored_contrast_test(Y: np.ndarray, # log-ratio transformed values, features as rows and samples as columns; any value where undetected
                           detected: np.ndarray, # booleans, same layout
                           censor: np.ndarray, # the bound below which each undetected value lies (the lowest value detected in its sample), same layout
                           cells: np.ndarray | list, # cell index of each sample, 0 to k - 1
                           C: np.ndarray, # the hypothesis over the cell means, rows x k
                           strata: list[list[list[np.ndarray]]] # for the detection guard: per tested variable, its strata (the levels of the other variables), each a list of the sample positions of its levels
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: # (p-value, F statistic, effect: C's row applied to Cohen's h of the detection rates for one row, else NaN) per feature
    "Tests a hypothesis about cell means for features absent from a whole cell, as censored_interaction_test does for the interaction of two factors: undetected values are censored below the lowest value detected in their sample, the censored-normal likelihood of one mean per cell is held against that of the cell means the hypothesis allows, through the F distribution, and a call also needs detection to differ beyond chance across the levels of each tested variable within the levels of the others"
    cell, C = np.asarray(cells), np.atleast_2d(np.asarray(C, dtype = float))
    k = C.shape[1]
    full = (cell[:, None] == np.arange(k)).astype(float)
    u, s, vt = np.linalg.svd(C)
    h = int((s > 1e-9 * s.max()).sum())
    reduced = full @ vt[h:].T  # cell means with C mu = 0
    pvals, fvals, effects = [], [], []
    for y, d, c in zip(np.asarray(Y, dtype = float), np.asarray(detected, dtype = bool), np.asarray(censor, dtype = float)):
        guard = max(_stratified_fisher([tuple((int(d[g].sum()), len(g)) for g in stratum) for stratum in var]) for var in strata) if strata else 1.0
        rate = np.array([d[cell == j].mean() if (cell == j).any() else np.nan for j in range(k)])
        effects.append(float(C[0] @ (2 * np.arcsin(np.sqrt(rate)))) if len(C) == 1 else np.nan)
        use = d | np.isfinite(c)
        dfr = use.sum() - k
        F = np.expm1(max(_censored_fit(reduced, use, y, d, c) - _censored_fit(full, use & np.isin(cell, np.unique(cell[d])), y, d, c), 0.0) * 2 / use.sum()) * dfr / h
        pvals.append(max(float(fdtrc(h, dfr, F)), guard) if dfr > 0 else np.nan)
        fvals.append(F)
    return np.array(pvals, dtype = float), np.array(fvals, dtype = float), np.array(effects, dtype = float)


def clr_transformation(df: pd.DataFrame, # dataframe with features as rows and samples as columns
                       group1: list[str | int], # column indices/names for first group of samples, usually control
                       group2: list[str | int], # column indices/names for second group of samples
                       gamma: float = 0.1, # degree of uncertainty that CLR assumption holds
                       custom_scale: float | dict = 0, # ratio total signal group2/group1 for scale model (or group_idx:mean/min dict for multivariate)
                       random_state: int | np.random.Generator | None = None, # optional random state for reproducibility
                       reference: list | None = None # subset of feature rows defining the log-ratio reference; defaults to all rows
                       ) -> pd.DataFrame: # CLR-transformed dataframe
    "performs the Center Log-Ratio (CLR) Transformation with scale model adjustment"
    if df.shape[1] and not pd.api.types.is_numeric_dtype(df.iloc[:, 0]):  # tolerate being handed the frame with its glycan/feature column still in front
        id_col = df.columns[0]
        out = clr_transformation(df.drop(columns = id_col), [c for c in (group1 or []) if c != id_col], [c for c in (group2 or []) if c != id_col], gamma = gamma, custom_scale = custom_scale, random_state = random_state, reference = reference)
        out.insert(0, id_col, df[id_col])
        return out
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    ref = (df if reference is None else df.loc[reference]).to_numpy(dtype = float)
    logs = np.log(np.where(ref > 0, ref,
                           np.nan))  # a column whose reference rows are all missing has no geometric mean; computing it by hand keeps that case silent instead of warning, since nansum of an all-NaN column is 0 with a count of 0
    cnt = np.isfinite(logs).sum(axis = 0)
    geometric_mean = np.where((cnt > 0) & ~(ref < 0).any(axis = 0),
                              np.exp(np.nansum(logs, axis = 0) / np.maximum(cnt, 1)),
                              np.nan)  # a negative abundance has no log, so the column stays undefined exactly as gmean left it
    clr_adjusted = np.zeros(df.shape, dtype = float)
    if (gamma or custom_scale) and not isinstance(custom_scale, dict):
        group1i = [df.columns.get_loc(c) for c in group1]
        group2i = [df.columns.get_loc(c) for c in group2] if group2 else group1i
        geometric_mean = -np.log2(geometric_mean)
        vals = df.to_numpy()  # the groups are taken by position, since selecting them as frames cost more than the transform itself on the many small per-glycosite frames
        if group2:
            clr_adjusted[:, group1i] = np.log2(vals[:, group1i]) + (geometric_mean[group1i] if not custom_scale else local_rng.normal(np.log2(1), gamma, (df.shape[0], len(group1))))
            condition = local_rng.normal(geometric_mean[group2i], gamma, (df.shape[0], len(group2))) if not custom_scale else \
                local_rng.normal(np.log2(custom_scale), gamma, (df.shape[0], len(group2)))
            clr_adjusted[:, group2i] = np.log2(vals[:, group2i]) + condition
        else:
            clr_adjusted[:, group1i] = np.log2(vals[:, group1i]) + local_rng.normal(geometric_mean[group1i], gamma, (df.shape[0], len(group1)))
    elif not group2 and isinstance(custom_scale, dict):
        for idx, group_id in enumerate(group1):
            scale_factor = custom_scale.get(group_id, 1)
            clr_adjusted[:, idx] = np.log2(df.iloc[:, idx]) + local_rng.normal(np.log2(scale_factor), gamma, df.shape[0])
    else:
        clr_adjusted = np.log2(df) - np.log2(geometric_mean)
    return pd.DataFrame(clr_adjusted, index = df.index, columns = df.columns)


def anosim(df: pd.DataFrame, # square distance matrix
           group_labels_in: list[str], # list of group membership for each sample
           permutations: int = 999,  # number of permutations to perform in ANOSIM test
           random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
           pairs: list | None = None  # the pair of each sample, for paired samples, whose labels are then only swapped within pairs
           ) -> tuple[float, float]:  # (ANOSIM R statistic [-1 to 1], p-value)
    "Performs analysis of similarity (ANOSIM) statistical test"
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    group_labels = list(group_labels_in)
    n = df.shape[0]
    if len(group_labels) != n:
        raise ValueError(
            f"anosim got {len(group_labels)} group labels for a {n}x{n} distance matrix; exactly one label per sample is required.")
    if len(set(group_labels)) < 2 or max(Counter(group_labels).values()) < 2:
        raise ValueError(
            f"anosim needs at least two groups and at least one group with more than one sample, otherwise within- or between-group distances are empty; got {dict(Counter(group_labels))}.")
    tril = np.tril_indices(n, k = -1)
    condensed_dist = df.values[tril]
    ranks = _average_ranks(condensed_dist)
    # Boolean array for within and between group comparisons
    group_matrix = np.equal.outer(group_labels, group_labels)
    within_group_indices = group_matrix[tril]
    # Shuffling positions draws the same swaps as shuffling the labels themselves, and comparing integer group codes at the lower triangle's endpoints tests only the pairs that are used, instead of rebuilding the index arrays and the full n x n label matrix per permutation
    codes, order = pd.factorize(np.asarray(group_labels))[0], list(range(n))
    # Mean ranks for within and between groups
    mean_rank_within = np.mean(ranks[within_group_indices])
    mean_rank_between = np.mean(ranks[~within_group_indices])
    # R statistic
    divisor = n * (n - 1) / 4
    R = (mean_rank_between - mean_rank_within) / divisor
    # Permutation test
    permuted_Rs = np.zeros(permutations)
    if pairs is not None:
        partner, pair = np.arange(n), np.unique(np.asarray(pairs), return_inverse = True)[1]
        for k in range(pair.max() + 1):
            partner[pair == k] = np.flatnonzero(pair == k)[::-1]
    for i in range(permutations):
        if pairs is None:
            local_rng.shuffle(order)
        else:
            order = np.where(local_rng.random(pair.max() + 1)[pair] < 0.5, partner, np.arange(n))
        permuted_codes = codes[order]
        permuted_within_group_indices = permuted_codes[tril[0]] == permuted_codes[tril[1]]
        perm_mean_rank_within = np.mean(ranks[permuted_within_group_indices])
        perm_mean_rank_between = np.mean(ranks[~permuted_within_group_indices])
        permuted_Rs[i] = (perm_mean_rank_between - perm_mean_rank_within) / divisor
    # Calculate the p-value
    p_value = (np.sum(permuted_Rs >= R) + 1) / (permutations + 1)
    return R, p_value


def _welch_anova(groups: list[np.ndarray], # one array per group, features as rows and samples as columns; NaN where unmeasured
                 scale_var: float = 0 # scale uncertainty of a sample's log-ratio, added to each group's variance
                 ) -> tuple[np.ndarray, np.ndarray]: # (F, p-value) per feature
    "Welch's ANOVA per row, with the variance of a log-ratio's scale in each group's weight"
    k = len(groups)
    with warnings.catch_warnings(), np.errstate(divide = 'ignore', invalid = 'ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)  # a group without two measurements of a feature leaves it untestable, which NaN says
        nj = np.stack([np.isfinite(g).sum(axis = 1) for g in groups], axis = 1)
        mj = np.stack([np.nanmean(g, axis = 1) for g in groups], axis = 1)
        wj = nj / (np.stack([np.nanvar(g, axis = 1, ddof = 1) for g in groups], axis = 1) + scale_var)
        share = wj / wj.sum(axis = 1, keepdims = True)
        tail = ((1 - share) ** 2 / (nj - 1)).sum(axis = 1)
        f_values = (wj * (mj - (share * mj).sum(axis = 1, keepdims = True)) ** 2).sum(axis = 1) / (k - 1) / (1 + 2 * (k - 2) / (k ** 2 - 1) * tail)
    return f_values, fdtrc(k - 1, (k ** 2 - 1) / (3 * tail), f_values)


def alpha_biodiversity_stats(df: pd.DataFrame, # square distance matrix
                             group_labels: list[str] # list of group membership for each sample
                             ) -> tuple[float, float] | None: # F statistic and p-value if groups have >1 sample, None otherwise
    "Performs Welch's ANOVA on the respective alpha diversity distance"
    group_counts = Counter(group_labels)
    if all(count > 1 for count in group_counts.values()):
        stat_outputs = pd.DataFrame({'group': group_labels, 'diversity': df.squeeze()})
        grouped_diversity = stat_outputs.groupby('group')['diversity'].apply(list).tolist()
        f_stat, pval = _welch_anova([np.asarray(g, dtype = float)[None] for g in grouped_diversity])
        return f_stat[0], pval[0]


@lru_cache(maxsize = 16)
def _permutation_labels(codes: tuple, # integer group code per sample
                        permutations: int, # number of random draws requested
                        seed: int | None = None # optional seed, so that the draws can be reproduced
                        ) -> np.ndarray: # label matrix whose first row is the observed labelling
    "Builds the label matrix of a permutation test once per design, enumerated exactly where the design has fewer distinct labellings than requested draws"
    n = len(codes)
    distinct = factorial(n) // int(np.prod([factorial(v) for v in Counter(codes).values()]))
    if n <= 8 and distinct <= permutations + 1:
        # A small design has very few distinct labellings, so enumerating them is both cheaper than sampling and free of Monte Carlo error
        P = np.array([list(codes)] + [list(r) for r in sorted(set(iter_permutations(codes)) - {codes})])
    else:
        P = np.vstack([np.asarray(codes), (np.random.default_rng(seed) if seed is not None else rng).permuted(np.tile(np.asarray(codes), (permutations, 1)), axis = 1)])
    P.setflags(write = False)  # cached, so a caller writing into it would change every later test of the same design
    return P


def permanova_with_permutation(df: pd.DataFrame, # square distance matrix
                               group_labels: list[str], # list of group membership for each sample
                               permutations: int = 999, # number of permutations for test
                               random_state: int | np.random.Generator | None = None # optional random state for reproducibility
                               ) -> tuple[float, float]: # (F statistic, p-value)
    "Performs permutational multivariate analysis of variance (PERMANOVA)"
    # The label matrix is cached, so the key has to be hashable and a Generator is drawn from once
    seed = random_state if random_state is None or isinstance(random_state, (int, np.integer)) else int(np.random.default_rng(random_state).integers(2 ** 32))
    D2 = np.square(np.asarray(df, dtype = float))
    codes, ug = pd.factorize(np.asarray(group_labels))
    n = len(codes)
    # The labelling depends only on the design, so it is built once and reused by every feature tested against it; the observed labelling rides along as row 0 so that a draw reproducing it stays a bitwise tie
    P = _permutation_labels(tuple(codes.tolist()), permutations, seed = seed)
    ss_within = np.zeros(len(P))
    for g in range(len(ug)):
        M = (P == g).astype(float)
        ss_within += ((M @ D2) * M).sum(axis = 1) / (2 * M.sum(axis = 1))
    ss_between = D2.sum() / (2 * n) - ss_within
    fs = (ss_between / max(len(ug) - 1, 1e-10)) / (ss_within / max(n - len(ug), 1e-10))
    return fs[0], (np.sum(fs[1:] >= fs[0]) + 1) / len(P)


def permanova_design(dist: np.ndarray | pd.DataFrame, # square distance matrix, in the order of the design's samples
                     design: dict, # from _design_matrix
                     hypothesis: tuple, # (cols, L, label) from _hypothesis
                     permutations: int = 999, # number of permutations
                     random_state: int | np.random.Generator | None = None # optional random state for reproducibility
                     ) -> tuple[float, float]: # (pseudo-F, p-value); NaN where the design leaves no residual df
    "PERMANOVA of a linear hypothesis of a design (McArdle and Anderson 2001), which for groups alone is permanova_with_permutation: what the hypothesis explains of the squared distances over what the whole design leaves, against permutations of the residuals of the design without the hypothesis (Freedman and Lane 1983), so that covariates, pairs, and other factors are held fixed. With a random intercept, a comparison within subjects holds each subject fixed, one between them compares the subjects' centroids, and one that takes a single sample per subject uses those samples alone"
    def basis(A):
        u, s, _ = np.linalg.svd(A, full_matrices = False)
        return u[:, s > 1e-10 * max(s.max(initial = 0), 1e-300)]

    D2, X, Xc, L = np.square(np.asarray(dist, dtype = float)), design['X'], design['X'][:, list(hypothesis[0])], np.atleast_2d(hypothesis[1])
    if design['random'] is not None:
        st, blocks = _strata(X, design['blocks']), design['blocks']
        W = _strata_weights(X, st, hypothesis)[0]
        used, own = np.abs(W).max(axis = 0) > 1e-9, st['means'](W.T).T  # the samples compared, and the part of the comparison between subjects
        if len(set(blocks[used])) == used.sum():
            D2, X, Xc = D2[np.ix_(used, used)], X[used], Xc[used]
        elif 2 * (own ** 2).sum() > (W ** 2).sum():
            M = (st['Z'] / st['Z'].sum(axis = 0)).T
            G = M @ (-0.5 * (D2 - D2.mean(axis = 0) - D2.mean(axis = 1)[:, None] + D2.mean())) @ M.T
            D2, X, Xc = np.diag(G) + np.diag(G)[:, None] - 2 * G, M @ X, M @ Xc
        else:
            X, Xc, L = np.column_stack([X, st['Z']]), np.column_stack([Xc, st['Z']]), np.column_stack([L, np.zeros((len(L), st['Z'].shape[1]))])
    n, (s, vt) = len(D2), np.linalg.svd(L)[1:]
    Q0 = basis(Xc @ vt[int((s > 1e-10).sum()):].T)  # the model under the hypothesis
    Qh, Qx = basis(Xc - Q0 @ (Q0.T @ Xc)), basis(X)
    dfr = n - Qx.shape[1]
    if dfr < 1:
        return np.nan, np.nan
    G = -0.5 * (D2 - D2.mean(axis = 0) - D2.mean(axis = 1)[:, None] + D2.mean())
    R = np.eye(n) - Qx @ Qx.T + Qh @ Qh.T
    G, gen = R @ G @ R, np.random.default_rng(random_state)
    fs, size = [], max(1, 2 ** 22 // (n * Qx.shape[1]))
    for i in range(0, permutations + 1, size):
        P = gen.permuted(np.tile(np.arange(n), (min(size, permutations + 1 - i), 1)), axis = 1)
        if not i:
            P[0] = np.arange(n)  # the observed order
        ssh, ssm = [(np.matmul(G, Q[P]) * Q[P]).sum(axis = (1, 2)) for Q in (Qh, Qx)]
        fs.append((ssh / Qh.shape[1]) / np.maximum((np.trace(G) - ssm) / dfr, 1e-300))
    fs = np.concatenate(fs)
    return float(fs[0]), float((fs >= fs[0] * (1 - 1e-10)).sum() / len(fs))


def alr_transformation(df: pd.DataFrame, # dataframe with features as rows and samples as columns
                       reference_component_index: int, # row index of feature to be used as reference
                       group1: list[str | int], # column indices/names for first group of samples, usually control
                       group2: list[str | int], # column indices/names for second group of samples
                       gamma: float = 0.1, # degree of uncertainty that CLR assumption holds
                       custom_scale: float | dict = 0, # ratio total signal group2/group1 for scale model (or group_idx:mean/min dict for multivariate)
                       random_state: int | np.random.Generator | None = None # optional random state for reproducibility
                       ) -> pd.DataFrame: # ALR-transformed dataframe
    "Given a reference feature, performs additive log-ratio transformation (ALR) on the data"
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    # Plain arrays, since get_procrustes_scores calls this once per feature and label-aligned pandas arithmetic dominated that loop
    X = df.to_numpy(dtype = float)
    reference_values = X[reference_component_index]
    alr_transformed = np.zeros(df.shape, dtype = float)
    group1i = [df.columns.get_loc(c) for c in group1]
    group2i = [df.columns.get_loc(c) for c in group2] if group2 else group1i
    if not isinstance(custom_scale, dict):
        if custom_scale:
            alr_transformed[:, group1i] = X[:, group1i] - (reference_values[group1i] - local_rng.normal(np.log2(1), gamma, len(group1i)))
        else:
            alr_transformed[:, group1i] = X[:, group1i] - reference_values[group1i]
        scale_adjustment = np.log2(custom_scale) if custom_scale else 0
        alr_transformed[:, group2i] = X[:, group2i] - (reference_values[group2i] - local_rng.normal(scale_adjustment, gamma, len(group2i)))
    else:
        for idx in range(df.shape[1]):
            group_id = group1[idx] if isinstance(group1[0], int) else group1[idx].split('_')[1]
            scale_factor = custom_scale.get(group_id, 1)
            reference_adjusted = reference_values[idx] - local_rng.normal(np.log2(scale_factor), gamma)
            alr_transformed[:, idx] = X[:, idx] - reference_adjusted
    # Drops the reference row by label and resets the index, as .drop(index = ...).reset_index(drop = True) did, and column-major so the frame holds its block in the layout drop's take produced
    return pd.DataFrame(np.asfortranarray(alr_transformed[~df.index.isin([df.index[reference_component_index]])]), columns = df.columns)


def get_procrustes_scores(df: pd.DataFrame, # dataframe with features as rows and samples as columns
                          group1: list[str | int], # column indices/names for first group of samples, usually control
                          group2: list[str | int], # column indices/names for second group of samples
                          paired: bool = False, # whether samples are paired (e.g. tumor & tumor-adjacent tissue)
                          custom_scale: float | dict = 0, # ratio total signal group2/group1 for scale model (or group_idx:mean/min dict)
                          random_state: int | np.random.Generator | None = None, # optional random state for reproducibility
                          reference: list | None = None # index labels of the rows that may be the reference and define the CLR it is compared with; default: all
                          ) -> tuple[list[float], list[float], list[float]]: # (Procrustes scores, correlations, variances: with two groups of the feature's CLR value over all samples, paired the mean square of its paired differences; with one group of its log2 values)
    "For each feature, estimates its value as ALR reference component"
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    if isinstance(group1[0], int):
        group1 = [df.columns.tolist()[k] for k in group1]
        group2 = [df.columns.tolist()[k] for k in group2]
    labels = df.iloc[:, 0]
    df = df.iloc[:, 1:].astype(float)
    ref_matrix = clr_transformation(df, group1, group2, gamma = 0, custom_scale = custom_scale, random_state = local_rng, reference = reference)
    df = np.log2(df)
    if group2:
        # A reference has to keep its log-ratio to the other features, since any shift of it between the groups moves every feature's log2FC; the
        # difference of its group variances said nothing about that and is near 0 by chance for many features of small groups
        clr_values = ref_matrix[group1 + group2].to_numpy()
        variances = np.mean((clr_values[:, :len(group1)] - clr_values[:, len(group1):]) ** 2, axis = 1) if paired else clr_values.var(axis = 1, ddof = 1)
    else:
        variances = abs(df[group1].var(axis = 1))
    ref_values = ref_matrix.to_numpy()
    procrustes_corr = []
    for i in range(df.shape[0]):
        P, Q = ref_values[~ref_matrix.index.isin([ref_matrix.index[i]])], alr_transformation(df, i, group1, group2, gamma = 0, custom_scale = custom_scale, random_state = local_rng).to_numpy()
        P, Q = P - P.mean(axis = 0), Q - Q.mean(axis = 0)
        # the best rotation and scale leave a disparity of 1 - (sum of singular values)^2 between unit-norm matrices
        procrustes_corr.append(np.linalg.svd((P / np.linalg.norm(P)).T @ (Q / np.linalg.norm(Q)), compute_uv = False).sum() ** 2)
    allowed = df.index.isin(df.index if reference is None else reference) & ~labels.duplicated(keep = False).to_numpy()
    return [a / max(b, 1e-8) if ok else -np.inf for a, b, ok in zip(procrustes_corr, variances, allowed)], procrustes_corr, variances


def get_additive_logratio_transformation(df: pd.DataFrame, # dataframe with features as rows and samples as columns
                                         group1: list[str | int], # column indices/names for first group of samples
                                         group2: list[str | int], # column indices/names for second group of samples
                                         paired: bool = False, # whether samples are paired (e.g. tumor & tumor-adjacent tissue)
                                         gamma: float = 0.1, # degree of uncertainty that CLR assumption holds
                                         custom_scale: float | dict = 0, # ratio total signal group2/group1 for scale model
                                         random_state: int | np.random.Generator | None = None, # optional random state for reproducibility
                                         reference: list | None = None # index labels of the rows that may be the reference, and the CLR reference if it falls back to CLR; default: all
                                         ) -> pd.DataFrame: # ALR-transformed dataframe
    "Identifies ALR reference component and transforms data according to ALR"
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    if group1 and isinstance(group1[0], int):
        group1, group2 = [df.columns[k] for k in group1], [df.columns[k] for k in group2]
    # A zero left by impute = False has no log; it gets the floor the CLR route adds, instead of an -inf that made the Procrustes search raise
    df = pd.concat([df.iloc[:, :1], df.iloc[:, 1:].astype(float).replace(0, 0.0000001)], axis = 1)
    scores, procrustes_corr, variances = get_procrustes_scores(df, group1, group2, paired = paired,
                                                               custom_scale = custom_scale, random_state = local_rng, reference = reference)
    ref_component = np.argmax(scores)
    ref_component_string = df.iloc[:, 0].values[ref_component]
    print(f"Reference component for ALR is {ref_component_string}, with Procrustes correlation of {procrustes_corr[ref_component]} and variance of {variances[ref_component]}")
    if procrustes_corr[ref_component] < 0.9 or variances[ref_component] > 0.1:
        print("Metrics of chosen reference component not good enough for ALR; switching to CLR instead.")
        df = df.astype({c: float for c in df.columns[1:]})
        df.iloc[:, 1:] = clr_transformation(df.iloc[:, 1:], group1, group2, gamma = gamma, custom_scale = custom_scale,
                                            random_state = local_rng, reference = reference)
        return df
    glycans = df.iloc[:, 0].values.tolist()
    glycans = glycans[:ref_component] + glycans[ref_component+1:]
    alr = alr_transformation(np.log2(df.iloc[:, 1:]), ref_component, group1, group2, gamma = gamma, custom_scale = custom_scale, random_state = local_rng)
    alr.insert(loc = 0, column = 'glycan', value = glycans)
    return alr


def correct_multiple_testing(pvals: list[float] | np.ndarray, # list of raw p-values
                             alpha: float, # p-value threshold for statistical significance
                             correction_method: str = "two-stage" # "two-stage" or "one-stage" Benjamini-Hochberg
                             ) -> tuple[list[float], list[bool]]: # (corrected p-values, significance True/False)
    "Corrects p-values for multiple testing, by default with the two-stage Benjamini-Hochberg procedure"
    pvals = list(pvals)
    if not pvals:
        return [], []
    corrpvals = bh_adjust(pvals, alpha, two_stage = correction_method == "two-stage")
    corrpvals = [p if p >= pvals[i] else pvals[i] for i, p in enumerate(corrpvals)]
    significance = [bool(p < alpha) for p in corrpvals]
    if len(significance) >= 10 and sum(significance) > 0.9 * len(significance):
        print("Possible significance inflation: more than 90% of tests are significant, which in log-ratio data can also come from a moved reference instead of from each feature. "
              "Proceed with caution, and consider running again with a higher gamma value.")
    return corrpvals, significance


def implied_by_containment(pvals: np.ndarray, # p-values of the tested motifs
                           significance: np.ndarray, # what the multiple-testing correction called
                           motifs: list[str], # tested motifs, in the order of pvals
                           dag, # containment DAG
                           directions: np.ndarray, # motifs x contrasts, which way each motif changed: two motifs changed alike when the dot product of their rows is positive
                           open_p: float = 0.25 # p-value up to which a motif can be called with a motif that contains it
                           ) -> np.ndarray: # significance with the implied calls, whose corrected p-values stay above alpha
    "A glycan carrying a motif carries everything contained in that motif, so a called motif's change is also a change among the carriers of what it contains. Such a motif is called with it if its total changed the same way and has p <= open_p. It takes two called motifs to start this, so that one false call cannot"
    p, called, pos = np.nan_to_num(np.asarray(pvals, dtype = float), nan = 1.0), np.array(significance, dtype = bool), {m: i for i, m in enumerate(motifs)}
    implied = called.copy()
    if called.sum() < 2:
        return implied
    for s in np.flatnonzero(called):
        seen, stack = set(), list(dag.predecessors(motifs[s])) if motifs[s] in dag else []
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(dag.predecessors(x))
        for a in [pos[x] for x in seen if x in pos]:
            if not called[a] and p[a] <= open_p and directions[a] @ directions[s] > 0:
                implied[a] = True
    return implied


def _inverse_trigamma(v: np.ndarray | float # positive values
                      ) -> np.ndarray | float: # x with trigamma(x) = v
    "Newton's inversion of the trigamma function (Smyth 2004)"
    x = 0.5 / v + 0.5
    for _ in range(50):
        tri = polygamma(1, x)
        dx = tri * (1 - tri / v) / polygamma(2, x)
        x += dx
        if np.max(np.abs(dx / x), initial = 0) < 1e-8:
            break
    return x


def moderated_variance(residual_var: np.ndarray, # per-feature within-group variance
                       df_resid: float | np.ndarray,  # residual degrees of freedom of the design; per-feature when missingness makes it vary
                       neighbors: list[list[int]] | None = None  # per-feature indices of containment neighbors, for a local prior
                       ) -> tuple[np.ndarray, np.ndarray]:  # (posterior variance per feature, posterior degrees of freedom per feature)
    "Empirical-Bayes moderation of feature variances; the prior is the geometric mean over each feature's containment neighborhood, or over all features when no graph is given. A variance at the floor (no spread at all) is moderated but takes no part in the prior"
    s2 = np.maximum(np.asarray(residual_var, dtype = float), 1e-12)
    # a feature without any spread, such as a glycosite's reference glycoform (its log-ratio against itself), says nothing about the typical variance, and at log(1e-12) it collapsed the prior of every feature
    info = s2 > 1e-12 if (s2 > 1e-12).any() else np.ones(len(s2), dtype = bool)
    d = np.maximum(np.broadcast_to(np.asarray(df_resid, dtype = float), s2.shape),
                   1e-6)  # a feature measured in fewer samples carries less information and must shrink harder, so the design df is kept per feature
    ls2 = np.log(s2)
    # Smyth's moment estimator for the prior degrees of freedom, so the amount of shrinkage is set by the data rather than chosen
    z = ls2 - digamma(d / 2) + np.log(d / 2)
    v = (np.var(z[info], ddof = 1) if info.sum() > 1 else 0.0) - np.mean(polygamma(1, d / 2)[info])
    cap = float(np.median(d[info])) / 8  # features sharing carriers share their sampling error, so the spread across them overstates how much the table knows about the prior
    if v <= 0 or not np.isfinite(v):
        d0 = cap  # variances look homogeneous, so shrink as hard as the cap allows
    else:
        # the prior may contribute a fraction of the typical feature's data, which stops a chance-homogeneous variance set from producing absurdly small p-values in tiny cohorts
        d0 = float(np.clip(2 * _inverse_trigamma(v), 0.1, cap))
    # Motifs that contain one another are measured on overlapping structures and so share measurement noise, which makes them a better variance reference than unrelated motifs
    prior = np.array([np.exp(np.mean(ls2[[j for j in nb + [i] if info[j]]])) if neighbors and any(info[j] for j in nb) else np.exp(np.mean(ls2[info]))
                      for i, nb in enumerate(neighbors if neighbors else [[]] * len(s2))])
    return (d0 * prior + d * s2) / (d0 + d), d + d0


def dag_neighbors(index: list[str], # feature labels in the order they are tested
                   dag # containment DAG, or None for a global prior
                   ) -> list[list[int]] | None: # per-feature positions of parents and children
    "Positions of each feature's parents and children in the containment DAG, for use as a local variance prior"
    if dag is None:
        return None
    pos = {g: i for i, g in enumerate(index)}
    return [sorted({pos[x] for x in list(dag.predecessors(g)) + list(dag.successors(g)) if x in pos}) if g in dag else []
            for g in index]


def _blocks(Y: np.ndarray, # features x samples, NaN where unmeasured
            X: np.ndarray, # design, samples x columns
            need: int | None = None # with a number, a block is skipped where one of the first need columns has no measured sample, the samples are too few for the model, or its columns are confounded
            ):
    "The least-squares fits of _covariate_fit and _linear_fit: one solve for every feature measured in every sample, one per feature for the rest (glycoproteomics leaves unmeasured cells NaN). Yields (features, samples used, design and values over them, solution, residual SS, rank)"
    ok = np.isfinite(Y)
    for rows, cols in ([np.flatnonzero(ok.all(axis = 1)), np.ones(Y.shape[1], dtype = bool)],) + tuple(([i], ok[i]) for i in np.flatnonzero(~ok.all(axis = 1))):
        if not len(rows):
            continue
        Xf, Yb = X[cols], Y[np.ix_(rows, np.flatnonzero(cols))].T
        if need is not None and (not Xf[:, :need].any(axis = 0).all() or Xf.shape[0] <= Xf.shape[1] or np.linalg.matrix_rank(Xf) < Xf.shape[1]):
            continue
        bf, _, rank, _ = np.linalg.lstsq(Xf, Yb, rcond = None)
        yield rows, cols, Xf, Yb, bf, ((Yb - Xf @ bf) ** 2).sum(axis = 0), rank


def _block_correlation(Y: np.ndarray, # features x samples, NaN where unmeasured
                       X: np.ndarray, # design, samples x columns
                       blocks: np.ndarray # block of each sample, such as its timepoint
                       ) -> float: # correlation of the samples of one block, given the design; 0 where the blocks add nothing or hold no replicates
    "One correlation within blocks for the whole table, as limma's duplicateCorrelation: every feature measured in all samples gives an estimate from its variance between and within blocks, averaged on Fisher's scale without the outer 15% on either side"
    Y, Z = Y[np.isfinite(Y).all(axis = 1)], (np.asarray(blocks)[:, None] == np.unique(blocks)).astype(float)
    XZ, M = np.column_stack([X, Z]), np.eye(len(X)) - X @ np.linalg.pinv(X)
    within = len(X) - np.linalg.matrix_rank(XZ)
    between = len(X) - within - np.linalg.matrix_rank(X)
    if not len(Y) or within < 1 or between < 1:
        return 0.0
    ssw = ((Y.T - XZ @ np.linalg.lstsq(XZ, Y.T, rcond = None)[0]) ** 2).sum(axis = 0)
    msw, msb, size = ssw / within, (((M @ Y.T) ** 2).sum(axis = 0) - ssw) / between, np.trace(Z.T @ M @ Z) / between
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        z = np.sort(np.arctanh(np.clip((msb - msw) / (msb + (size - 1) * msw), -0.99, 0.99)))
    z = z[np.isfinite(z)]
    k = int(0.15 * len(z))
    return max(float(np.tanh(z[k:len(z) - k].mean())), 0.0) if len(z) else 0.0


def _strata(X: np.ndarray, # design, samples x columns
            blocks: np.ndarray # the subject of each sample, as an integer
            ) -> dict: # 'means' (a function: samples x columns to their subjects' means, per sample), 'Qx' and 'Qw' (orthonormal bases of the design and of its part within subjects), 'dw' and 'db' (residual df within and between subjects), 'k' (what a subject's variance is multiplied by in the mean square between subjects: the samples per subject, where all have the same number), 'size' (samples of its subject, per sample), 'Z' (subject indicators)
    "Splits the residuals of a design into what varies within and between the levels of a random effect, as the error strata of a split-plot analysis"
    Z = (blocks[:, None] == np.unique(blocks)).astype(float)
    size = Z @ Z.sum(axis = 0)

    def means(M):
        return Z @ (Z.T @ M) / size[:, None]

    (Qx, sx, _), (Qw, sw, _) = [np.linalg.svd(A, full_matrices = False) for A in (X, X - means(X))]
    Qx, Qw = Qx[:, sx > 1e-10 * sx.max()], Qw[:, sw > 1e-10 * sx.max()]
    dw = len(X) - Z.shape[1] - Qw.shape[1]
    db = len(X) - Qx.shape[1] - dw
    return dict(means = means, Qx = Qx, Qw = Qw, dw = dw, db = db, k = (len(X) - ((Z.T @ Qx) ** 2).sum()) / db if db else 1.0, size = size, Z = Z)


def _strata_weights(X: np.ndarray, # design, samples x columns
                    strata: dict, # from _strata
                    hypothesis: tuple, # (cols, L, label) from _hypothesis
                    ratio: float = 0.0 # variance between subjects over the variance within them; above 0, the estimates are by generalized least squares
                    ) -> tuple[np.ndarray, np.ndarray, float, bool]: # (weights of the samples in each row's estimate, whose covariance over a sample's variance within subjects is weights @ weights.T, that covariance, share of the mean square between subjects in the error of the estimates (1 minus it is that of the one within), whether the rows are the hypothesis itself); without rows where the samples cannot test it
    "The generalized least squares estimates of a hypothesis as weights over the samples, and which error stratum they are tested against: a comparison within subjects has share 0, one between subjects with equally many samples share 1. A term these samples cannot estimate whole is tested on what remains of it, as nested lm fits in R do"
    Xc, L, shrink = X[:, list(hypothesis[0])], np.atleast_2d(hypothesis[1]), (1 - 1 / np.sqrt(1 + strata['size'] * max(ratio, 0.0)))[:, None]

    def white(M):  # the symmetric square root of the inverse covariance, up to a constant
        return M - shrink * strata['means'](M)

    Xw = white(Xc)
    W = white((L @ np.linalg.pinv(Xw, rcond = 1e-10)).T).T
    whole = np.abs(W @ Xc - L).max(initial = 0) <= 1e-8 * max(np.abs(L).max(), 1)
    if not whole:
        W = W[:0]
        if ((np.abs(L) > 1e-12).sum(axis = 1) == 1).all():
            own = np.abs(L).any(axis = 0)
            R = Xw[:, own] - Xw[:, ~own] @ np.linalg.lstsq(Xw[:, ~own], Xw[:, own], rcond = None)[0]
            u, s, _ = np.linalg.svd(R, full_matrices = False)
            W = white(u[:, s > 1e-8 * np.linalg.norm(Xw, 2)]).T
    T = W @ W.T
    share = float(np.trace(np.linalg.solve(T, (W @ strata['Z']) @ (W @ strata['Z']).T))) / len(W) / strata['k'] if len(W) else 0.0
    return W, T, 0.0 if share < 1e-9 else 1.0 if abs(share - 1) < 1e-9 else share, whole


def _random_fit(Y: np.ndarray, # features x samples, NaN where unmeasured
                design: dict, # from _design_matrix, with a random effect; its 'pool' (from an earlier fit of the whole table) is used where it has one
                hypothesis: tuple # (cols, L, label) from _hypothesis
                ) -> dict: # as from _linear_fit, with 'pool' (between-over-within variance ratio typical of the table, spread of its logarithm across features)
    "The linear mixed model with a random intercept, (1 | subject). Every feature has a mean square within and one between subjects, and each comparison is tested against the mixture of the two its estimate varies by, with Satterthwaite's df, which in balanced data are the exact tests of a split-plot analysis (paired tests within subjects, tests of subject means between them). Features share information in two ways: one typical ratio of the two variances sets the generalized least squares weights, and each mean square is shrunk toward the other times that ratio, as far as the ratio agrees across features beyond sampling error"
    X, blocks, ok, pool = design['X'], design['blocks'], np.isfinite(Y), design.get('pool')
    whole = _strata(X, blocks)
    share = _strata_weights(X, whole, hypothesis)[2]
    if (share and not whole['db']) or (share != 1 and not whole['dw']):
        raise ValueError(f"'{design['formula']}' leaves no variance {'between' if share and not whole['db'] else 'within'} the levels of '{design['random']}' to test {hypothesis[2]} against; a comparison {'between them needs two or more of them per group' if share and not whole['db'] else 'within them needs more samples of each'}.")
    masks, which = np.unique(ok, axis = 0, return_inverse = True)
    groups = [(np.flatnonzero(which.ravel() == i), mask, _strata(X[mask], blocks[mask])) for i, mask in enumerate(masks) if mask.any()]
    msw, msb, dw, db, k, rank = np.full((6, len(Y)), np.nan)
    for rows, mask, st in groups:
        y = Y[np.ix_(rows, mask)].T
        within = y - st['means'](y)
        ssw = ((within - st['Qw'] @ (st['Qw'].T @ within)) ** 2).sum(axis = 0)
        ssb = np.maximum(((y - st['Qx'] @ (st['Qx'].T @ y)) ** 2).sum(axis = 0) - ssw, 0)
        dw[rows], db[rows], k[rows], rank[rows] = st['dw'], st['db'], st['k'], st['Qx'].shape[1]
        msw[rows], msb[rows] = ssw / max(st['dw'], 1), ssb / max(st['db'], 1)
    use = (dw > 0) & (db > 0) & (msw > 1e-12) & (msb > 1e-12)
    if pool is None:
        ratio, spread = 0.0, np.inf
        if use.any():
            lr = np.log(msb[use] / msw[use]) - digamma(db[use] / 2) + np.log(db[use] / 2) + digamma(dw[use] / 2) - np.log(dw[use] / 2)
            ratio = (np.exp(lr.mean()) - 1) / k[use].mean()
            for _ in range(20):  # with equally many samples per feature this is the solution already
                ratio = max(ratio + (lr - np.log1p(k[use] * ratio)).mean() / (k[use] / (1 + k[use] * ratio)).mean(), -0.999 / k[use].max())
            if use.sum() >= 10:  # the spread of a ratio across fewer features says too little, and each stratum then stands on its own
                spread = max(np.var(lr - np.log1p(k[use] * ratio), ddof = 1) - (polygamma(1, dw[use] / 2) + polygamma(1, db[use] / 2)).mean(), 0.0)
        pool = (float(ratio), float(spread))
    ratio, spread = pool
    ew, eb = dw.copy(), db.copy()  # df with those of the prior
    if np.isfinite(spread) and use.any():
        typical, (w0, b0) = np.maximum(1 + k[use] * ratio, 1e-3), [2 * _inverse_trigamma(spread + polygamma(1, d[use] / 2)) for d in (db, dw)]
        ew[use], eb[use] = dw[use] + w0, db[use] + b0
        msw[use], msb[use] = (dw[use] * msw[use] + w0 * msb[use] / typical) / ew[use], (db[use] * msb[use] + b0 * msw[use] * typical) / eb[use]
    q = len(np.atleast_2d(hypothesis[1]))
    est, var, ssh, s2, dfr, n, qs = np.full((len(Y), q), np.nan), *np.full((6, len(Y)), np.nan)
    for rows, mask, st in groups:
        W, T, b, full = _strata_weights(X[mask], st, hypothesis, ratio = ratio)
        if not len(W) or (b and not st['db']) or (b != 1 and not st['dw']):
            continue
        y = Y[np.ix_(rows, mask)]
        e = y @ W.T
        e[np.abs(e) <= 1e-12 * np.sqrt(np.outer((y ** 2).sum(axis = 1), np.diag(T)))] = 0  # a feature that does not change has a change of 0, not the rounding of the weights
        ssh[rows], qs[rows] = (e * np.linalg.solve(T, e.T).T).sum(axis = 1), len(W)
        if full:
            est[rows], var[rows] = e, T[0, 0] if q == 1 else np.nan
        pw, pb = (1 - b) * msw[rows], b * msb[rows]
        s2[rows] = np.maximum(pw + pb, np.minimum(msw[rows], msb[rows]) if b > 1 else 0)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            dfr[rows], n[rows] = [np.where(s2[rows] > 0, s2[rows] ** 2 / (pw ** 2 / np.maximum(a, 1) + pb ** 2 / np.maximum(c, 1)), (b != 1) * a + (b != 0) * c) for a, c in ((ew[rows], eb[rows]), (dw[rows], db[rows]))]
    return dict(ssr = s2 * dfr, dfr = dfr, n = n + rank, full = rank == X.shape[1], scale = 1.0, sd = np.sqrt(np.where(db > 0, msw + (msb - msw) / k, msw)), est = est, ssh = ssh, q = qs, var = var, pool = pool)


def _linear_fit(Y: np.ndarray, # features x samples, in the order of the design's samples, NaN where unmeasured
                design: dict, # from _design_matrix
                hypothesis: tuple | None = None, # (cols, L, label) from _hypothesis
                blocks: np.ndarray | None = None, # block of each sample, for samples that are not independent
                rho: float = 0.0 # correlation of the samples of one block, as from _block_correlation; above 0, the fit is by generalized least squares
                ) -> dict: # 'ssr', 'dfr', 'n' (units fit: samples, or pairs within subjects), 'full' (whether no column dropped out), 'scale' (2 where pairs within subjects were fit as their differences, else 1), 'sd' (residual standard deviation of the units fit, with a random effect that of one sample, between and within subjects together); with a hypothesis 'est' (features x its rows), 'ssh', 'q' (its degrees of freedom) and, for one row, 'var' (its variance over the residual variance); NaN for a feature the samples it was measured in cannot fit or test
    "Least squares of every feature on a design, over the samples it was measured in, as R's lm does (a column those samples leave empty or confounded drops out, which leaves a hypothesis testable as long as it does not involve that column, and a term is then tested on the levels that remain, as anova() of nested lm fits does). A design of cells alone (each combination of its categorical variables its own mean) is solved in closed form, as cell means and the variance pooled within them; a subject term with at most two samples per subject, as the differences within subjects, which a paired two-group or paired 2 x 2 design turns into cells again; a random intercept, by _random_fit"
    X, Y = design['X'], np.asarray(Y, dtype = float)
    if design.get('random') is not None:
        return _random_fit(Y, design, hypothesis)
    if rho > 0:  # samples of a block correlate: whitened over the samples a feature was measured in, they are independent again
        out, ok, V = {}, np.isfinite(Y), np.where(np.asarray(blocks)[:, None] == np.asarray(blocks), rho, 0.0) + (1 - rho) * np.eye(len(X))
        for mask in np.unique(ok, axis = 0):
            rows, W = (ok == mask).all(axis = 1), np.linalg.inv(np.linalg.cholesky(V[np.ix_(mask, mask)]))
            for k, v in _linear_fit(Y[np.ix_(rows, mask)] @ W.T, {**design, 'X': W @ X[mask], 'data': None}, hypothesis = hypothesis).items():
                if np.ndim(v):
                    out.setdefault(k, np.zeros((len(Y), *np.shape(v)[1:]), dtype = v.dtype))[rows] = v
                else:
                    out[k] = v
        return out
    p = X.shape[1]
    cols, L = (list(range(p)), np.zeros((0, p))) if hypothesis is None else (list(hypothesis[0]), np.atleast_2d(hypothesis[1]))
    scale, data, levels = 1.0, design.get('data'), design['levels']
    for s in [s for s in levels if design['coding'].get((s,)) == ('contrast',) and len(design['term_columns'][(s,)]) == len(levels[s]) - 1] if data is not None else []:
        own = [0] + design['term_columns'][(s,)]
        rest = [k for k, c in enumerate(cols) if c in own]
        if len(own) == p or data[s].astype(str).value_counts().max() > 2 or [cols[k] for k in rest] != own or np.abs(L[:, rest]).max(initial = 0) > 1e-12:
            continue
        # one mean per subject (s) and at most two samples each: the difference within each subject with two fits the other columns, with twice the residual variance, and a sample alone fits its own mean; each difference is taken in the direction that makes its design row's first nonzero entry positive, so pairs that differ alike share a cell
        ecols, sv = [c for c in range(p) if c not in own], data[s].astype(str).to_numpy()
        pairs = np.array([np.flatnonzero(sv == x) for x in levels[s] if (sv == x).sum() == 2]).reshape(-1, 2)
        XD = X[pairs[:, 1]][:, ecols] - X[pairs[:, 0]][:, ecols]
        flip = np.where(XD[np.arange(len(XD)), (XD != 0).argmax(axis = 1)] < 0, -1.0, 1.0)
        Y, X, scale = (Y[:, pairs[:, 1]] - Y[:, pairs[:, 0]]) * flip, XD * flip[:, None], 2.0
        L, cols, p = np.delete(L, rest, axis = 1), [ecols.index(c) for c in cols if c in ecols], len(ecols)
        break
    ok = np.isfinite(Y)

    def solve(Xd, Lh):  # residual SS, df, units and whether every column was estimable, for the design Xd, and the estimates of the hypothesis Lh over its columns with their covariance over the residual variance
        m, q = len(Y), len(Lh)
        ss, df, n, full, est, W = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan), np.zeros(m, dtype = bool), np.full((m, q), np.nan), np.full((m, q, q), np.nan)
        cells, code = np.unique(Xd, axis = 0, return_inverse = True)
        if len(cells) == Xd.shape[1] == np.linalg.matrix_rank(cells):  # one mean per cell: L b = C mu with C = L T^-1 (T the cells' rows), whose covariance is C diag(1 / n) C'; a cell without samples drops out where C does not involve it
            K, C = [code.ravel() == c for c in range(len(cells))], Lh @ np.linalg.inv(cells)
            cnt = np.stack([ok[:, k].sum(axis = 1) for k in K], axis = 1)
            mu = np.stack([np.nansum(Y[:, k], axis = 1) for k in K], axis = 1) / np.maximum(cnt, 1)
            fit = cnt.sum(axis = 1) > (cnt > 0).sum(axis = 1)
            ss[fit] = sum(np.nansum((Y[fit][:, k] - mu[fit, c, None]) ** 2, axis = 1) for c, k in enumerate(K))
            df[fit], n[fit], full[fit] = cnt[fit].sum(axis = 1) - (cnt[fit] > 0).sum(axis = 1), cnt[fit].sum(axis = 1), (cnt[fit] > 0).all(axis = 1)
            fit &= ~((cnt == 0) & (np.abs(C) > 1e-9).any(axis = 0)).any(axis = 1)
            est[fit], W[fit] = mu[fit] @ C.T, np.einsum('qc,fc,rc->fqr', C, 1 / np.maximum(cnt[fit], 1), C)
            return ss, df, n, full, est, W
        for rows, _, Xf, _, b, r, rank in _blocks(Y, Xd):
            if len(Xf) <= rank:
                continue  # no residual df
            ss[rows], df[rows], n[rows], full[rows] = r, len(Xf) - rank, len(Xf), rank == Xd.shape[1]
            sing, Vt = np.linalg.svd(Xf)[1:]
            if np.abs(Lh @ Vt[rank:].T).max(initial = 0) <= 1e-8 * max(np.abs(Lh).max(initial = 0), 1):  # otherwise the hypothesis involves a column the measured samples leave empty or confounded
                LV = Lh @ Vt[:rank].T / sing[:rank]
                est[rows], W[rows] = (Lh @ b).T, LV @ LV.T
        return ss, df, n, full, est, W

    ssr, dfr, n, full, est, W = solve(X, L if len(cols) == p else np.zeros((0, p)))
    if len(cols) < p:  # a type II term: its sum of squares in the model of the terms that do not contain it, over the residual variance of the whole design
        est, W = solve(X[:, cols], L)[4:]
    est[np.abs(est) <= 1e-12 * np.sqrt(np.nansum(Y ** 2, axis = 1)[:, None] * np.einsum('fqq->fq', W))] = 0  # a feature that does not change has a change of 0, not the rounding of the fit
    ssh, fin, q = np.full(len(Y), np.nan), np.isfinite(dfr) & np.isfinite(W).all(axis = (1, 2)), np.where(np.isfinite(dfr), float(len(L)), np.nan)
    ssh[fin] = (est[fin] * np.linalg.solve(W[fin], est[fin][..., None])[..., 0]).sum(axis = 1)
    if len(L) and ((np.abs(L) > 1e-12).sum(axis = 1) == 1).all() and np.allclose(np.abs(L).max(axis = 1), 1):
        # a term (each row one of its columns) that the measured samples cannot estimate whole is tested on what remains of it: the model without the term against the model with it, as nested lm fits in R
        Xc, red = X[:, cols], [k for k in range(len(cols)) if not np.abs(L[:, k]).any()]
        for i in np.flatnonzero(np.isfinite(dfr) & ~fin):
            m = ok[i]
            (bf, _, rf, _), (br, _, rr, _) = [np.linalg.lstsq(Xc[m][:, c], Y[i, m], rcond = None) for c in (list(range(len(cols))), red)]
            if rf > rr:
                ssh[i], q[i] = ((Y[i, m] - Xc[m][:, red] @ br) ** 2).sum() - ((Y[i, m] - Xc[m] @ bf) ** 2).sum(), rf - rr
    q[np.isnan(ssh)] = np.nan
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        out = dict(ssr = ssr / scale, dfr = dfr, n = n, full = full, scale = scale, sd = np.sqrt(ssr / dfr))
    if hypothesis is not None:
        out.update(est = np.where(fin[:, None], est, np.nan), ssh = ssh / scale, q = q, var = np.where(fin, W[:, 0, 0] * scale, np.nan) if len(L) == 1 else np.full(len(Y), np.nan))
    return out


def _moderated_test(s2: np.ndarray, # residual variance per feature
                    dfr: np.ndarray | float, # its degrees of freedom, per feature or shared
                    est: np.ndarray | None = None, # one contrast's estimate per feature, for a t test
                    var: np.ndarray | float | None = None, # with est, its variance factor (its variance over the residual variance)
                    ssh: np.ndarray | None = None, # instead of est, the hypothesis sum of squares of q contrasts per feature, for an F test
                    q: int = 1, # number of contrasts in ssh
                    neighbors: list[list[int]] | None = None, # per-feature positions of containment neighbors, as from dag_neighbors, for a local variance prior
                    moderate: bool = True, # whether to moderate the residual variances, over the features with a finite variance and residual df
                    scale_var: float = 0.0, # scale uncertainty added to each residual variance (gamma^2, twice that for paired changes)
                    treat: float | None = None # TREAT (McCarthy and Smyth 2009): for a t test the least change of interest, for an F test the noncentrality it implies times the residual variance
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: # (p-value, t or F statistic, moderated residual variance) per feature
    "The t test of one contrast of a linear model, or the F test of several, against residual variances moderated toward their containment neighborhoods (a feature the model cannot fit takes no part); with treat, against a least change of interest instead of none"
    s2, dfp = np.array(s2, dtype = float), np.array(np.broadcast_to(dfr, np.shape(s2)), dtype = float)
    ok = np.isfinite(s2) & (dfp > 0)
    if moderate and ok.sum() > 1:
        pos = np.cumsum(ok) - 1
        s2[ok], dfp[ok] = moderated_variance(s2[ok], df_resid = dfp[ok], neighbors = None if neighbors is None else [[int(pos[j]) for j in neighbors[i] if ok[j]] for i in np.flatnonzero(ok)])
    elif moderate:
        s2 = np.maximum(s2, 1e-12)  # the floor of moderated_variance, which a lone feature skips, so that no change without any variance is p = 1, not 0 / 0
    v = s2 + scale_var
    if ssh is not None:
        stat = ssh / q / v
        return (1 - ncfdtr(q, dfp, treat / v, stat) if treat else fdtrc(q, dfp, stat)), stat, s2
    se = np.sqrt(v * var)
    return (stdtr(dfp, -(np.abs(est) - treat) / se) + stdtr(dfp, -(np.abs(est) + treat) / se) if treat else 2 * stdtr(dfp, -np.abs(est / se))), est / se, s2


def context_terms(parts: np.ndarray, # a parent's parts x samples, NaN where a part has no measurement
                  groups: np.ndarray | list | None = None, # group label of each sample, in column order (not needed with model)
                  paired: bool = False, # whether the two groups are pairs, in the same order
                  covariates: pd.DataFrame | pd.Series | dict | None = None, # per-sample nuisance variables indexed by sample name, as in _covariate_fit
                  samples: list | None = None, # sample names in column order, needed with covariates or factor
                  factor: np.ndarray | list | None = None, # labels of a second factor crossed with the groups, in column order: each context is then tested for their interaction (with paired, for whether the paired changes differ between its levels)
                  model = None # instead of groups and the options after them, a function of the contexts' log-ratios (contexts x samples, NaN where unmeasured) returning the hypothesis mean square, residual sum of squares, residual df and hypothesis df per context, NaN where untestable
                  ) -> np.ndarray: # one row per context: group mean square, residual sum of squares, residual df, group df, weight
    "The terms of an F test per context of a parent, each part against the rest of the parent. A sample's closure and scale cancel in log2(part / rest), so these tests need no reference frame and no scale uncertainty; two parts are one context. The weight is the part's label-blind share of the parent, or the rest's if smaller, so a rare part counts for little. A context without two measured samples in two groups keeps its weight, with NaN terms"
    m = np.nan_to_num(parts)
    if len(m) < 2:
        return np.zeros((0, 5))
    total, m = m.sum(axis = 0), m if len(m) > 2 else m[:1]
    rest = total - m
    L = np.log2(np.where(m > 1e-6, m, np.nan)) - np.log2(np.where(rest > 1e-6, rest, np.nan))
    out = np.full((len(L), 5), np.nan)
    out[:, 4] = np.maximum(np.minimum(m.mean(axis = 1), rest.mean(axis = 1)) / total.mean(), 1e-3)
    if model is not None:
        out[:, :4] = np.column_stack(model(L))
        return out
    garr = np.asarray(groups)
    if factor is not None and paired:  # the change of each pair, compared between the levels of the factor as groups of changes
        farr, first = np.asarray(factor), np.unique(garr)[0]
        L = np.hstack([L[:, (garr != first) & (farr == f)] - L[:, (garr == first) & (farr == f)] for f in np.unique(farr)])
        garr, paired, factor = np.repeat(np.unique(farr), [((garr == first) & (farr == f)).sum() for f in np.unique(farr)]), False, None
    elif factor is not None:  # the interaction given both main effects and the covariates; a context the model cannot fit keeps NaN terms
        _, ssr, dfc, ssb, _, _ = _covariate_fit(L, garr, covariates, samples, factor = factor)
        keep, h = np.isfinite(ssr), (len(np.unique(garr)) - 1) * (len(np.unique(factor)) - 1)
        out[keep, :4] = np.column_stack([ssb[keep] / h, ssr[keep], dfc[keep], np.full(keep.sum(), h)])
        return out
    if paired:
        D = L[:, L.shape[1] // 2:] - L[:, :L.shape[1] // 2]
        keep = np.isfinite(D).sum(axis = 1) >= 2
        D, n = D[keep], np.isfinite(D[keep]).sum(axis = 1)
        out[keep, :4] = np.column_stack([n * np.nanmean(D, axis = 1) ** 2, np.nanvar(D, axis = 1, ddof = 1) * (n - 1), n - 1, np.ones(len(n))])
        return out
    levels = np.unique(garr)
    ng = np.stack([np.isfinite(L[:, garr == g]).sum(axis = 1) for g in levels], axis = 1)
    keep = (ng >= 2).sum(axis = 1) >= 2
    L, ng = L[keep], ng[keep]
    means = np.stack([np.nansum(L[:, garr == g], axis = 1) for g in levels], axis = 1) / np.maximum(ng, 1)
    grand = (means * ng).sum(axis = 1, keepdims = True) / ng.sum(axis = 1, keepdims = True)
    ssb, k = (ng * (means - grand) ** 2).sum(axis = 1), (ng > 0).sum(axis = 1)
    ssw, dfr = sum(np.nansum((L[:, garr == g] - means[:, [i]]) ** 2, axis = 1) for i, g in enumerate(levels)), ng.sum(axis = 1) - k
    if covariates is not None:  # the groups given the covariates, as the marginal values; a context the model cannot fit keeps the one-way terms
        _, ssr, dfc, ssbc, _, _ = _covariate_fit(L, garr, covariates, samples)
        fit = np.isfinite(ssr)
        ssb, ssw, dfr = np.where(fit, ssbc, ssb), np.where(fit, ssr, ssw), np.where(fit, dfc, dfr)
    out[keep, :4] = np.column_stack([ssb / (k - 1), ssw, dfr, k - 1])
    return out


def _covariate_fit(X: np.ndarray, # features x samples, NaN where a cell was never measured
                   groups: np.ndarray | list, # group label of each sample, in column order
                   covariates: pd.DataFrame | pd.Series | dict, # per-sample nuisance variables indexed by sample name (a dict maps sample name to the value of one covariate)
                   samples: list, # sample names in column order
                   factor: np.ndarray | list | None = None, # labels of a second factor crossed with the groups, in column order: the model is then one mean per cell of the two, and the group SS their interaction given both main effects
                   contrast: np.ndarray | list | None = None # hypotheses about the cell means, one row each, over the cells in sorted order (groups, and with factor its levels within each group): the group SS is then theirs, and with one row the variance factor its own
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]: # (adjusted values, residual SS, residual df, group SS given the covariates, variance factor of group 2 - group 1, of the interaction contrast of a 2 x 2 design or of a single contrast, covariate columns)
    "Fits every feature as group means plus covariates (y = G.beta + Z.gamma) and returns the values with the covariate part removed, so group means of the adjusted values are the adjusted group effects, together with what a t or F test of the groups, or of any contrasts of the cell means, needs"
    cov = pd.DataFrame(index = list(samples)) if covariates is None else covariates.copy() if isinstance(covariates, pd.DataFrame) else pd.Series(covariates).to_frame()
    if cov.index.duplicated().any():
        raise ValueError(f"covariates lists samples more than once ({cov.index[cov.index.duplicated()].unique().tolist()[:5]}); give one value per sample.")
    missing = [s for s in samples if s not in cov.index]
    if missing:
        raise ValueError(f"covariates has no value for samples {missing[:5]}{' ...' if len(missing) > 5 else ''}; index it by sample name, with a value for every sample tested.")
    cov = cov.loc[list(samples)]
    if cov.isna().any().any():
        raise ValueError(f"covariates has missing values for {cov.index[cov.isna().any(axis = 1)].tolist()[:5]}; every tested sample needs a value.")
    parts = []
    for c in cov.columns:
        v = cov[c]
        # a numeric covariate with more than two values is a slope; anything else (status, sex, batch, a 0/1 flag) is a factor with one column per level beyond the first
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) and v.nunique() > 2:
            parts.append(((v - v.mean()) / (v.std() or 1)).to_numpy(dtype = float)[:, None])
        else:
            parts.append(pd.get_dummies(v.astype(str), drop_first = True, dtype = float).to_numpy())
    Z = np.hstack(parts) if parts else np.zeros((len(samples), 0))
    Z = Z[:, Z.std(axis = 0) > 0]
    Z = Z - Z.mean(axis = 0)  # centered, so removing the covariate part leaves each feature's overall level where it was
    levels, codes = np.unique(np.asarray(groups), return_inverse = True)
    G = (codes[:, None] == np.arange(len(levels))).astype(float)
    full, reduced = np.hstack([G, Z]), np.hstack([np.ones((len(codes), 1)), Z])
    if factor is not None:  # one mean per cell against the additive model of groups and factor, whose difference is the interaction
        fcodes = np.unique(np.asarray(factor), return_inverse = True)[1]
        cells, ccodes = np.unique(codes * (fcodes.max() + 1) + fcodes, return_inverse = True)
        reduced = np.hstack([reduced[:, :1], G[:, 1:], (fcodes[:, None] == np.arange(1, fcodes.max() + 1)).astype(float), Z])
        G = (ccodes[:, None] == np.arange(len(cells))).astype(float)
        full = np.hstack([G, Z])
    C = None if contrast is None else np.atleast_2d(np.asarray(contrast, dtype = float))
    if C is not None and (C.shape[1] != G.shape[1] or np.linalg.matrix_rank(C) < len(C)):
        raise ValueError(f"contrast needs one column per cell ({G.shape[1]}: the groups, and with factor its levels within each group, in sorted order) and rows that are linearly independent.")
    if np.linalg.matrix_rank(full) < full.shape[1]:
        raise ValueError("The covariates are confounded with the groups or with each other (a covariate is constant within each group, repeats the grouping, or repeats another covariate), so their effects cannot be told apart.")
    n, p = X.shape[0], Z.shape[1]
    adj, ssr, dfr, ssb, cvar = np.full(X.shape, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for rows, cols, Xf, Y, bf, ss, _ in _blocks(X, full, need = G.shape[1]):
        Xr = reduced[cols]
        ssr[rows] = ss
        dfr[rows] = Xf.shape[0] - Xf.shape[1]
        adj[np.ix_(rows, np.flatnonzero(cols))] = (Y - Z[cols] @ bf[Xf.shape[1] - p:]).T
        if C is not None:  # the Wald form of the contrasts' sum of squares, (C.b)' (C V C')^-1 C.b, with V the cell means' part of (X'X)^-1
            W, est = C @ np.linalg.inv(Xf.T @ Xf)[:G.shape[1], :G.shape[1]] @ C.T, C @ bf[:G.shape[1]]
            ssb[rows], cvar[rows] = (est * np.linalg.solve(W, est)).sum(axis = 0), W[0, 0] if len(C) == 1 else np.nan
            continue
        ssb[rows] = ((Y - Xr @ np.linalg.lstsq(Xr, Y, rcond = None)[0]) ** 2).sum(axis = 0) - ssr[rows]
        if len(levels) == 2 and factor is None:
            V = np.linalg.inv(Xf.T @ Xf)
            cvar[rows] = V[0, 0] + V[1, 1] - 2 * V[0, 1]
        elif len(levels) == 2 and G.shape[1] == 4:  # the interaction contrast of a 2 x 2 design: the cells in the order (1, 1), (1, 2), (2, 1), (2, 2) of group and factor
            c = np.array([1.0, -1.0, -1.0, 1.0])
            cvar[rows] = c @ np.linalg.inv(Xf.T @ Xf)[:4, :4] @ c
    return adj, ssr, dfr, ssb, cvar, p


def meta_analysis(effect_sizes: np.ndarray | list[float], # per-study effect sizes
                  variances: np.ndarray | list[float], # variance of each effect size
                  model: str = 'random', # 'fixed' or 'random' effects
                  leave_one_out: bool = False # also pool with each study dropped in turn
                  ) -> dict: # pooled effect, CI, p-value, tau2/Q/I2, per-study weights, optional leave-one-out
    "Fixed/random-effects pooling (DerSimonian-Laird) with heterogeneity statistics and optional leave-one-out sensitivity"
    if model not in ('fixed', 'random'):
        raise ValueError(f"meta_analysis got model='{model}'; must be 'fixed' or 'random'.")
    eff, var = np.asarray(effect_sizes, dtype = float), np.asarray(variances, dtype = float)
    if len(eff) != len(var):
        raise ValueError(f"meta_analysis got {len(eff)} effect sizes for {len(var)} variances; exactly one variance per effect size is required.")
    var = np.maximum(var, 1e-12)
    w = 1 / var
    fixed = float(np.dot(w, eff) / w.sum())
    # Cochran's Q is defined under fixed-effect weights, which is what the DerSimonian-Laird moment estimator of tau2 assumes
    q, dfree = float(np.dot(w, (eff - fixed) ** 2)), len(eff) - 1
    c = w.sum() - np.sum(w ** 2) / w.sum()
    tau2 = max((q - dfree) / c, 0.0) if dfree > 0 and c > 0 else 0.0
    if model == 'random':
        w = 1 / (var + tau2)
    pooled = float(np.dot(w, eff) / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    z = pooled / se if se > 0 else 0.0
    out = {'effect': pooled, 'se': se, 'ci_low': pooled - 1.96 * se, 'ci_high': pooled + 1.96 * se, 'z': float(z),
           'p_val': float(2 * ndtr(-abs(z))), 'tau2': tau2, 'Q': q, 'Q_df': dfree,
           'Q_p_val': float(chdtrc(dfree, q)) if dfree > 0 else np.nan,
           'I2': float(max(0.0, (q - dfree) / q) * 100) if q > 0 and dfree > 0 else 0.0,
           'weights': (w / w.sum()).tolist(), 'model': model, 'k': len(eff)}
    if leave_one_out:
        out['leave_one_out'] = [meta_analysis(np.delete(eff, i), np.delete(var, i), model = model) for i in
                                range(len(eff))] if len(eff) > 2 else []  # dropping one of two studies leaves a single-study pool, which is the input effect back again and carries no sensitivity information
    return out


def omega_squared(row: pd.Series | np.ndarray | pd.DataFrame, # values for one feature, or a whole feature x sample frame
                  groups: list[str] # list indicating group membership with indices per column
                  ) -> float | pd.Series: # effect size as omega squared, per feature
    "Calculates Omega squared, as an effect size in an ANOVA setting"
    X = np.atleast_2d(np.asarray(row, dtype = float))
    g = np.asarray(groups)
    if len(g) != X.shape[1]:
        raise ValueError(
            f"omega_squared got {len(g)} group labels for {X.shape[1]} samples; exactly one label per sample is required.")
    ug = np.unique(g)
    if X.shape[1] <= len(ug):
        raise ValueError(
            f"omega_squared needs more samples than groups, got {X.shape[1]} samples for {len(ug)} groups; with one sample per group there is no within-group variance and the effect size is undefined.")
    ns = np.stack([np.isfinite(X[:, g == u]).sum(axis = 1) for u in ug],
                  axis = 1)  # per-feature group sizes, so an unmeasured sample drops out instead of turning the whole row into NaN
    group_means = np.stack([np.nanmean(X[:, g == u], 1) for u in ug], 1)
    n_tot = ns.sum(axis = 1)
    grand_mean = np.nansum(X, axis = 1) / n_tot
    ss_between = (((group_means - grand_mean[:, None]) ** 2) * ns).sum(1)
    ss_total = np.nansum((X - grand_mean[:, None]) ** 2, axis = 1)
    mse_resid = (ss_total - ss_between) / (n_tot - len(ug))
    denom = ss_total + mse_resid
    out = np.divide(ss_between - (len(ug) - 1) * mse_resid, denom, out = np.where(np.isnan(denom), np.nan, 0.0), where = denom > 0)  # a feature without any variance, such as a glycosite's ALR reference glycoform, has no effect (it was 0 / 0, or noise when rounding left it some)
    return pd.Series(out, index = row.index) if isinstance(row, pd.DataFrame) else (out if np.ndim(row) > 1 else out[0])


def get_glycoform_diff(df_res: pd.DataFrame, # result from .motif.analysis.get_differential_expression
                       alpha: float = 0.05, # significance threshold for testing
                       level: str = 'peptide' # analyze at 'peptide' or 'protein' level
                       ) -> pd.DataFrame: # df with differential expression results, p-vals (Cauchy combination), significance, effect sizes (Cohen's d)
    "Calculates differential expression of glycoforms from either a peptide or a whole protein"
    from glycowork.motif.processing import split_glycoform_id
    label_col = 'Glycosite' if 'Glycosite' in df_res.columns else 'Glycan'
    labels = [split_glycoform_id(k)[0] for k in df_res[label_col]]  # per-glycosite motifs keep the underscores of their names out of the site
    labels = [s.rpartition('_')[0] or s for s in labels] if level == 'protein' else labels  # the accession is everything in front of the site, which can hold underscores itself (A1AG1_HUMAN)
    # plain Series, since every group pandas hands the lambda deep-copies the attrs of df_res, once per glycosite
    grouped = pd.Series(1 / np.tan(np.pi * np.clip(df_res['p-val'].to_numpy(float), 1e-300, 0.99))).groupby(labels).mean().pipe(lambda c: np.arctan2(1, c) / np.pi)  # Cauchy combination, which holds whatever the dependence between a site's glycoforms
    mean_effect_size = pd.Series(df_res['Effect size'].to_numpy()).groupby(labels).mean()
    pvals, sig = correct_multiple_testing(grouped, alpha)
    df_out = type(df_res)(
        {'Glycosite': grouped.index, 'corr p-val': pvals, 'significant': sig, 'Effect size': mean_effect_size.values})
    for attr in ('_contrasts', '_paired', '_glyco_name', '_provenance'):
        if hasattr(df_res, attr):
            object.__setattr__(df_out, attr, getattr(df_res, attr))
    df_out.attrs.update({**df_res.attrs, 'alpha': alpha, 'test': 'Cauchy combination test', 'level': level})
    return df_out.sort_values(by = 'corr p-val')


def partial_corr(x: np.ndarray, # typically values from a column or row
                 y: np.ndarray, # typically values from a column or row
                 controls: np.ndarray, # variables correlated with x or y
                 motifs: bool = False # whether to analyze full sequences or motifs
                 ) -> tuple[float, float]: # (regularized partial correlation coefficient, p-value from Spearman correlation of residuals, each control costing a degree of freedom)
    "Compute regularized partial correlation of x and y, controlling for multiple other variables in controls"
    x, y, k = np.asarray(x, dtype = float), np.asarray(y, dtype = float), 0 if controls.size == 0 else controls.shape[1]
    if k:
        # Ridge regression on centered data, solved for both responses at once
        C = controls - controls.mean(axis = 0)
        beta = np.linalg.solve(C.T @ C + (0.1 if motifs else 0.25) * np.eye(k), C.T @ np.column_stack([x - x.mean(), y - y.mean()]))
        x, y = x - controls @ beta[:, 0], y - controls @ beta[:, 1]
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        r = np.corrcoef(_average_ranks(x), _average_ranks(y))[0, 1]
    return float(r), float(_spearman_pvals(r, len(x), controls = k))


def estimate_technical_variance(df: pd.DataFrame, # dataframe with abundances in cols
                                group1: list[str | int], # column indices/names for first group of samples
                                group2: list[str | int], # column indices/names for second group of samples
                                num_instances: int = 128, # number of Monte Carlo instances to sample
                                gamma: float = 0.1, # uncertainty parameter for CLR transformation scale
                                custom_scale: float | dict = 0,  # ratio total signal group2/group1 for scale model
                                random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
                                reference: list | None = None  # index labels of the rows whose geometric mean is each sample's CLR reference (e.g., without features absent from a whole group); default: all
                                ) -> pd.DataFrame:  # transformed df (features, samples*num_instances) with CLR-transformed Monte Carlo instances
    "Monte Carlo sampling from Dirichlet distribution with relative abundances as concentration, followed by CLR transformation"
    local_rng = np.random.default_rng(random_state) if random_state is not None else rng
    df = df.apply(lambda col: (col / col.sum()) * 5000, axis = 0)
    features, samples = df.shape
    ref = slice(None) if reference is None else df.index.get_indexer(reference)
    transformed_data = np.zeros((features, samples, num_instances))
    for j in range(samples):
        # a component with a concentration far below 1 draws 0 or 1e-300, whose log is no measurement, so draws are floored at the share impute_and_normalize gives a feature absent from a group (1e-7 %)
        dirichlet_samples = np.maximum(local_rng.dirichlet(np.maximum(df.iloc[:, j].to_numpy(float), 1e-6), num_instances).T, 1e-9)
        if isinstance(custom_scale, dict) or custom_scale:
            for n in range(num_instances):
                sample_instance = pd.DataFrame(dirichlet_samples[:, n])
                transformed_data[:, j, n] = clr_transformation(sample_instance, sample_instance.columns.tolist(), [],
                                                               gamma = gamma, custom_scale = custom_scale,
                                                               random_state = local_rng, reference = None if reference is None else ref.tolist()).squeeze()
        else:
            # CLR on a single column is just log2(x) minus the log2 geometric mean, plus the gamma uncertainty term
            log_samples = np.log2(np.where(dirichlet_samples > 0, dirichlet_samples, np.nan))
            log_gmean = np.nanmean(log_samples[ref], axis = 0)
            transformed_data[:, j, :] = log_samples + local_rng.normal(-log_gmean, gamma, (features, num_instances))
    columns = [col for col in df.columns for _ in range(num_instances)]
    transformed_data_2d = transformed_data.reshape((features, samples * num_instances))
    transformed_df = pd.DataFrame(transformed_data_2d, columns = columns)
    return transformed_df


def perform_tests_monte_carlo(group_a: pd.DataFrame, # rows as features, columns as sample instances from one condition
                              group_b: pd.DataFrame, # rows as features, columns as sample instances from one condition
                              num_instances: int = 128,  # number of Monte Carlo instances to sample
                              paired: bool = False,  # whether samples are paired (e.g. tumor & tumor-adjacent tissue)
                              alpha: float = 0.05,  # error rate the within-instance FDR correction is calibrated to
                              fixed_pvals: np.ndarray | None = None  # per-feature p-values that replace every instance's test where not NaN (e.g., detection tests of features absent from a whole group)
                              ) -> tuple[list[float], list[float], list[float]]:  # (uncorrected p-vals, corrected p-vals, effect sizes)
    "Perform tests on each Monte Carlo instance, apply Benjamini-Hochberg correction, calculate effect sizes"
    num_features, _ = group_a.shape
    avg_uncorrected_p_values, avg_corrected_p_values, avg_effect_sizes = np.zeros(num_features), np.zeros(num_features), np.zeros(num_features)
    n_a, n_b = group_a.shape[1] // num_instances, group_b.shape[1] // num_instances
    arr_a = group_a.values.reshape(num_features, n_a, num_instances)
    arr_b = group_b.values.reshape(num_features, n_b, num_instances)
    for instance in range(num_instances):
        sample_a, sample_b = arr_a[:, :, instance], arr_b[:, :, instance]
        instance_p_values = np.nan_to_num(_ttest_pvalue(sample_b, sample_a, paired = paired), nan = 1.0)
        if fixed_pvals is not None:
            instance_p_values = np.where(np.isnan(fixed_pvals), instance_p_values, fixed_pvals)
        instance_effect_sizes = cohen_d(sample_b, sample_a, paired = paired)[0]
        # Apply Benjamini-Hochberg correction for multiple testing within the instance
        avg_uncorrected_p_values += instance_p_values
        avg_corrected_p_values += bh_adjust(instance_p_values, alpha)
        avg_effect_sizes += instance_effect_sizes
    avg_uncorrected_p_values /= num_instances
    avg_corrected_p_values /= num_instances
    avg_corrected_p_values = [p if p >= avg_uncorrected_p_values[i] else avg_uncorrected_p_values[i] for i, p in enumerate(avg_corrected_p_values)]
    avg_effect_sizes /= num_instances
    return avg_uncorrected_p_values, avg_corrected_p_values, avg_effect_sizes


@lru_cache(maxsize = 8)
def _spearman_null(n: int # number of samples, at most 9, since the null enumerates all n! rank orders
                   ) -> np.ndarray: # sorted |r| of every rank order, read-only
    "The full permutation null of Spearman's r on n untied samples"
    base = np.arange(n) - (n - 1) / 2
    null = np.sort(np.abs((np.array(list(iter_permutations(range(n)))) - (n - 1) / 2) @ base) / (base @ base))
    null.flags.writeable = False
    return null


def spearman_exact_pvals(r: np.ndarray | float, # Spearman correlation(s), all computed on the same n untied samples
                         n: int # number of samples, at most 9, since the null enumerates all n! rank orders
                         ) -> np.ndarray | float: # two-sided p-value(s); NaN where r is NaN
    "Exact two-sided p-values of Spearman correlations from their full permutation null, for small n where the t approximation used by spearmanr is badly anti-conservative"
    null = _spearman_null(n)
    return np.where(np.isnan(r), np.nan, 1 - np.searchsorted(null, np.abs(r) - 1e-9) / len(null))[()]  # [()] gives a float for a scalar r; the tolerance keeps a float-noisy r from dropping below its own null value


def _spearman_pvals(r: np.ndarray | float, # Spearman correlation(s), all on the same n samples
                    n: int, # number of samples
                    controls: int = 0 # variables regressed out of both sides first, each costing a degree of freedom
                    ) -> np.ndarray: # two-sided p-value(s); NaN where r is NaN
    "Spearman p-values: the exact null up to 9 samples; from 10, the larger of the t approximation and the Edgeworth series of AS 89, since the t runs anti-conservative in the tails and the series falls to 0 beyond p ~ 1e-4; after controls, the t with n - 2 - controls degrees of freedom, which holds at every n"
    if not controls and n <= 9:
        return spearman_exact_pvals(r, n)
    r, dof = np.asarray(r, dtype = float), n - 2 - controls
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        p = 2 * stdtr(dof, -np.abs(r * np.sqrt(dof / ((1 + r) * (1 - r)))))
    if controls:
        return p
    b, x = 1 / n, -(np.abs(r) - 6 / (n * (n ** 2 - 1))) * np.sqrt(n - 1)  # P(R >= r): AS 89 counts the observed rank order into the tail
    y = x ** 2
    u = x * b * (0.2274 + b * (0.2531 + 0.1745 * b) + y * (-0.0758 + b * (0.1033 + 0.3932 * b) - y * b * (0.0879 + 0.0151 * b - y * (0.0072 - 0.0831 * b + y * b * (0.0131 - 0.00046 * y)))))
    return np.clip(np.maximum(p, 2 * (ndtr(x) - u * np.exp(-y / 2))), np.exp(np.log(2) - gammaln(n + 1)), 1)  # no rank order is rarer than 2 / n!


def hsic(x: np.ndarray, # first variable; 1-D or (n_samples, n_features)
         y: np.ndarray, # second variable; same n_samples as x
         sigma: float | None = None # RBF bandwidth; per-variable median heuristic if None
         ) -> tuple[float, float]: # (HSIC statistic, analytical p-value via gamma approximation)
    "Hilbert-Schmidt Independence Criterion with analytical p-value (Gretton et al. 2005) to measure dependency between variables"
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim == 1: x = x[:, None]
    if y.ndim == 1: y = y[:, None]
    n = x.shape[0]
    sq_x = np.sum((x[:, None] - x[None, :]) ** 2, axis = -1)
    sq_y = np.sum((y[:, None] - y[None, :]) ** 2, axis = -1)
    # a constant variable has no positive distance to take the median of, and its kernel is all ones whatever the bandwidth
    sx = np.sqrt(np.median(sq_x[sq_x > 0]) + 1e-10) if sigma is None and sq_x.any() else sigma or 1.0
    sy = np.sqrt(np.median(sq_y[sq_y > 0]) + 1e-10) if sigma is None and sq_y.any() else sigma or 1.0
    H = np.eye(n) - 1.0 / n
    Kc = H @ np.exp(-sq_x / (2 * sx ** 2)) @ H
    Lc = H @ np.exp(-sq_y / (2 * sy ** 2)) @ H
    stat = np.trace(Kc @ Lc) / (n - 1) ** 2
    ev_K = np.linalg.eigvalsh(Kc)
    ev_L = np.linalg.eigvalsh(Lc)
    ev_K, ev_L = ev_K[ev_K > 1e-12] / n, ev_L[ev_L > 1e-12] / n
    # Under H0 the statistic is a weighted sum of chi2(1) terms with weights lambda_i * mu_j, so matching its first two moments gives a gamma tail that is symmetric in x and y
    w = np.outer(ev_K, ev_L).ravel()
    mean_T, var_T = w.sum(), 2 * (w ** 2).sum()
    return stat, (float(
        gammaincc(mean_T ** 2 / var_T, max(stat, 0) * (n - 1) ** 2 / n / (var_T / mean_T))) if var_T > 0 else 1.0)  # rounding can push an independent statistic below 0, where the gamma tail is 1


def _pca(X: np.ndarray, # samples as rows, features as columns
         n_components: int | None = None # components to keep; all by default
         ) -> tuple[np.ndarray, np.ndarray]: # (scores, share of the total variance per component)
    "Principal components by SVD, each signed so that its largest loading is positive, as scikit-learn signs them"
    U, S, Vt = np.linalg.svd(X - X.mean(axis = 0), full_matrices = False)
    signs = np.sign(Vt[np.arange(len(S)), np.argmax(np.abs(Vt), axis = 1)])
    return (U * S * signs)[:, :n_components], (S ** 2 / (S ** 2).sum())[:n_components]


def pvca(data: pd.DataFrame | np.ndarray, # features as rows and samples as columns, log-ratio transformed (e.g., CLR)
         factors: dict[str, list | np.ndarray], # factor name : label per sample in column order, e.g., {'batch': batch_labels, 'group': group_labels}
         n_components: int = 10 # number of leading principal components to decompose
         ) -> dict[str, float]: # percentage of variance explained per factor, plus 'residual'
    "Principal variance component analysis: the variance share of each factor (e.g., batch vs. biological group), from type II sums of squares on the leading principal components, weighted by the variance they explain"
    X = np.asarray(data, dtype = float).T
    out = dict.fromkeys([*factors, 'residual'], 0.0)
    if not X.std(axis = 0).any():
        return out  # no variance to decompose, and PCA would divide by a zero total
    scores, shares = _pca(X, n_components = min(n_components, X.shape[0] - 1, X.shape[1]))
    dummies = {k: pd.get_dummies(np.asarray(v)).to_numpy(dtype = float)[:, 1:] for k, v in factors.items()}
    for y, w in zip(scores.T, shares):
        ss_total = np.sum((y - y.mean()) ** 2)
        if ss_total < 1e-10:
            continue
        # residual sum of squares without each factor in turn ('residual': the full model), so a factor only claims variance the others cannot explain
        ss_res = {k: np.sum((y - (D := np.column_stack([np.ones(len(y))] + [d for j, d in dummies.items() if j != k])) @ np.linalg.lstsq(D, y, rcond = None)[0]) ** 2) for k in out}
        for k in factors:
            out[k] += w * (ss_res[k] - ss_res['residual']) / ss_total
        out['residual'] += w * ss_res['residual'] / ss_total
    total = sum(out.values())
    return {k: 100 * v / total if total > 1e-10 else 0.0 for k, v in out.items()}


def cosinor_fit(y: np.ndarray | list[float], # one feature's (log-ratio transformed) values across samples
                t: np.ndarray | list[float], # time of each sample (e.g., hours); repeated values are replicates of one timepoint
                period: float = 24, # rhythm period, in the units of t
                scale_var: float = 0 # scale uncertainty of a sample's log-ratio, added to its variance
                ) -> dict[str, float | np.ndarray]: # mesor, amplitude, acrophase (peak time, in units of t), r_squared, f_stat, p_value, beta (mesor, cosine and sine coefficients), y_hat (fit at each unique timepoint)
    "Single-harmonic cosinor, fitted by least squares to every sample and F-tested against the intercept-only model"
    y, unique_t = np.asarray(y, dtype = float), np.unique(t)
    X, X_unique = [np.column_stack([np.ones(len(x)), np.cos(2 * np.pi * x / period), np.sin(2 * np.pi * x / period)]) for x in (np.asarray(t, dtype = float), unique_t.astype(float))]
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond = None)
    ss_res, ss_tot, df_res, q = np.sum((y - X @ beta) ** 2), np.sum((y - y.mean()) ** 2), len(y) - rank, rank - 1  # one of cosine and sine is all that timepoints half a period apart resolve
    f_stat = max(ss_tot - ss_res, 0) / q / (max(ss_res / df_res, 1e-12) + scale_var) if df_res > 0 and q > 0 else 0.0  # the variance floor of _moderated_test, so that a constant feature has no rhythm
    return {'mesor': beta[0], 'amplitude': np.hypot(beta[1], beta[2]), 'acrophase': (np.arctan2(beta[2], beta[1]) * period / (2 * np.pi)) % period,
            'r_squared': 1 - ss_res / ss_tot if ss_tot > 0 else 0.0, 'f_stat': f_stat, 'p_value': fdtrc(q, df_res, f_stat) if f_stat > 0 else 1.0, 'beta': beta, 'y_hat': X_unique @ beta}


def _bh(p_sorted, alpha):
    n = len(p_sorted)
    ecdf = np.arange(1, n + 1)/n
    corr = np.minimum.accumulate((p_sorted/ecdf)[::-1])[::-1].clip(max = 1)
    rej = p_sorted <= ecdf*alpha
    if rej.any():
        rej[:np.nonzero(rej)[0].max()] = True
    return rej, corr


def bh_adjust(pvals: list[float] | np.ndarray, # raw p-values
              alpha: float, # error rate the correction is calibrated to; two-stage output is only valid at this alpha
              two_stage: bool = True # add the Benjamini-Krieger-Yekutieli pi0 estimation step
              ) -> np.ndarray: # Benjamini-Hochberg adjusted p-values
    "Benjamini-Hochberg adjusted p-values, optionally with two-stage pi0 estimation"
    p = np.asarray(pvals, dtype = float)
    tested = np.flatnonzero(~np.isnan(p))  # an untestable feature (NaN p-value) is no hypothesis; sorted last, it would turn every adjusted p-value into NaN
    order = tested[np.argsort(p[tested])]
    ps, n = p[order], len(order)
    rej, corr = _bh(ps, alpha)
    if two_stage and 0 < (r1 := int(rej.sum())) < n:
        n0 = float(n - r1)
        _, corr = _bh(ps, alpha * n / n0)
        corr = (corr * (n0 / n)).clip(max = 1)
    out = np.full(len(p), np.nan)
    out[order] = corr
    return out