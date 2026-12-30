from __future__ import annotations
import inspect
from functools import wraps
from pathlib import Path
import re
import warnings
import pandas as pd
import numpy as np
from collections import Counter
from itertools import combinations, product as iter_product
from math import comb, factorial, prod
from typing import Any, Callable
from scipy.special import fdtrc, stdtr, stdtrit

from glycowork.glycan_data import loader
from glycowork.glycan_data.loader import strip_suffixes, GlycoDataFrame, nx
from glycowork.glycan_data.design import _parse_formula, _design_matrix, _hypothesis, _layout, _encode
from glycowork.glycan_data.stats import (LogisticModel, _logistic_fit, _roc_curve, _roc_auc, _pca, cohen_d, _ttest_pvalue, _studentized_range_sf, _studentized_range_isf, _welch_anova, _average_ranks, _spearman_pvals, mahalanobis_distance, mahalanobis_variance,
                                         impute_and_normalize, JTKTest,
                                         get_alphaN, TST_grouped_benjamini_hochberg,
                                         compare_inter_vs_intra_group, replace_outliers_winsorization, hotellings_t2,
                                         sequence_richness, shannon_diversity_index, simpson_diversity_index,
                                         get_equivalence_test, clr_transformation, anosim, permanova_with_permutation, permanova_design,
                                         alpha_biodiversity_stats, get_additive_logratio_transformation,
                                         correct_multiple_testing, implied_by_containment, meta_analysis, bh_adjust,
                                         omega_squared, moderated_variance, _moderated_test, dag_neighbors, context_terms, manova_design, _linear_fit, _block_correlation,
                                         get_glycoform_diff, partial_corr,
                                         estimate_technical_variance,
                                         perform_tests_monte_carlo, detection_test, censored_interaction_test, censored_contrast_test)
from glycowork.motif.processing import enforce_class, process_for_glycoshift, split_glycoform_id, is_composition, GLYCOFORM_ID
from glycowork.glycan_data.data_entry import read_abundances
from glycowork.motif.annotate import (annotate_dataset, quantify_motifs, create_correlation_network,
                                      group_glycans_core, group_glycans_sia_fuc, group_glycans_N_glycan_type,
                                      load_lectin_lib, get_motif_dag, get_composition_dag, get_motif_atoms, get_composition_atoms, _motif_sequence,
                                      create_lectin_and_motif_mappings, lectin_motif_scoring, deduplicate_motifs, _learn_motifs)
from glycowork.motif.graph import subgraph_isomorphism, _glycan_graph, _sl
from glycowork.motif.draw import check_kwargs, finish, subplots, vc


def _glycans_to_column(df: pd.DataFrame  # Abundance table, glycans in the first column or in the index
                       ) -> pd.DataFrame:  # The table with glycans in the first column
    "Moves glycans held in the index into the first column, the layout the analysis functions read; otherwise the first sample was taken for the glycans"
    return df.copy().reset_index() if len(df) and df.shape[1] and not isinstance(df.iloc[0, 0], str) and isinstance(df.index[0], str) else df  # the deep copy consolidates a one-block-per-column frame, on which inserting the column raised a PerformanceWarning


def _mostly_N(glycans: pd.Series # glycan of each row
              ) -> bool: # whether these are more than 50 glycans, most of them N-glycans
    "Decides between ALR and CLR where no transform is given; on all glycans, since the first one alone made the choice depend on the order of the rows"
    return len(glycans) > 50 and sum(isinstance(g, str) and enforce_class(g, "N") for g in glycans) > len(glycans) / 2


def _abundance_input(*names: str  # Parameters taking an abundance table, a file path, or a shipped dataset name
                   ) -> Callable:  # Decorator for analysis entry points
    "Reads paths and dataset names with read_abundances and moves glycans from the index into the first column; a glycoproteomics parameter defaulting to None is then decided on the row labels of the first table"
    def decorator(func):
        sig = inspect.signature(func)
        detect = 'glycoproteomics' in sig.parameters and sig.parameters['glycoproteomics'].default is None

        @wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            for name in names:
                if name in bound.arguments:
                    x = bound.arguments[name]
                    bound.arguments[name] = _glycans_to_column(read_abundances(x) if isinstance(x, (str, Path)) else x)
            if detect and bound.arguments.get('glycoproteomics') is None:
                df = bound.arguments[names[0]]
                bound.arguments['glycoproteomics'] = len(df) > 0 and all(GLYCOFORM_ID.fullmatch(str(k)) for k in df.iloc[:, 0])  # decided on the labels, which survive pd.DataFrame(), to_csv, and a reader; attrs did not, and outlived a collapse to compositions
            return func(*bound.args, **bound.kwargs)
        return wrapper
    return decorator


@_abundance_input('df')
def preprocess_data(
        df: pd.DataFrame | str | Path,  # Input dataframe or filepath (.csv/.xlsx)
        group1: list[str | int] | None = None,  # Column indices/names for first group; default: from the frame's contrasts
        group2: list[str | int] | None = None,  # Column indices/names for second group; default: from the frame's contrasts
        experiment: str = "diff",  # Type of experiment: "diff" or "anova"
        motifs: bool = False,  # Analyze motifs instead of sequences; with glycoproteomics, motifs are quantified per glycosite (protein_site_motif)
        glycoproteomics: bool = False, # Whether rows are glycoforms, ordered by composition containment instead of substructure containment
        feature_set: str | list[str] = ['exhaustive', 'known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        paired: bool | None = None,  # Whether samples are paired; default: from the frame
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        min_samples: float = 0.1,  # Min fraction (0-1) of non-zero samples required
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, which the tests of get_differential_expression and get_glycanova add to their variance
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        monte_carlo: bool = False,  # Use Monte Carlo simulation to control for technical variation (will take longer to run)
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        circadian: bool = False,  # data for a rhythm test: every imputed value gets a draw of the prediction error, so imputed replicates keep the spread of measured ones
        motif_dag: bool = True # Build the containment DAG, which with CLR also weights each motif in the per-sample reference at 1 / sqrt(1 + its parents and children); without it motifs are centered on their plain geometric mean (the Aitchison geometry)
) -> tuple[pd.DataFrame, pd.DataFrame, list[str | int], list[str | int]]:  # (transformed df, untransformed df, group1 labels, group2 labels)
    "Preprocesses glycomics data by imputing missing values with impute_biosynthetic, applying CLR/ALR transformations to escape compositional bias, and optionally quantifying glycan motifs"
    if group1 is None and isinstance(df, GlycoDataFrame) and df._contrasts:
        group1, group2 = list(df.group1), list(df.group2)
    if group2 is None:
        group2 = []
    if not group1:
        raise ValueError(
            "No groups given: pass group1 (and group2 for a two-group comparison) as lists of column names or column indices; groups are only inferred automatically from a GlycoDataFrame that carries contrasts.")
    if paired is None:
        paired = df.paired if isinstance(df, GlycoDataFrame) else False
    prov = (getattr(df, '_glyco_name', ''), getattr(df, '_provenance', {}))
    missing = [c for c in group1 + group2 if (
        c not in df.columns if isinstance(c, str) else not 0 < c < len(df.columns))] if experiment == "diff" else []
    if missing:
        raise ValueError(
            f"Samples {missing} are not in the input; group1/group2 take sample column names (e.g., {', '.join(map(str, df.columns[1:4]))}) or column indices from 1 to {len(df.columns) - 1}.")
    if not isinstance(group1[0], str) and experiment == "diff":
        columns_list = df.columns.tolist()
        group1 = [columns_list[k] for k in group1]
        group2 = [columns_list[k] for k in group2]
    if experiment == "diff" and paired and group2 and len(group1) != len(group2):  # checked here, since the ALR reference search pairs the groups before any caller could
        raise ValueError(
            f"For paired samples, group1 and group2 have to be the same size; got {len(group1)} and {len(group2)}.")
    if experiment == "diff" and (overlap := [c for c in group1 if c in group2]):  # a shared sample duplicated its column, which crashed deep in the transforms
        raise ValueError(f"Samples {overlap} are in both group1 and group2; every sample belongs to one group.")
    if experiment == "anova" and len(group1) > df.shape[1] - 1:  # labels pair with sample columns by position, so a surplus label raised an IndexError
        raise ValueError(f"{len(group1)} group labels were given for {df.shape[1] - 1} sample columns; pass one label per sample column, in column order.")
    gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
    df = df[[gcol] + [c for c in df.columns if c != gcol]].iloc[:, :len(group1) + 1].fillna(
        0) if experiment == "anova" else df.loc[
        :, [gcol] + group1 + group2].fillna(0)
    # Drop rows with all zero, followed by outlier removal and imputation & normalization
    df = df.loc[~(df.iloc[:, 1:] == 0).all(axis = 1)].reset_index(drop = True)
    protect = None
    if glycoproteomics:
        sites = pd.Series([split_glycoform_id(k)[0] for k in df.iloc[:, 0]])
        seen = (df.iloc[:, 1:] > 0).groupby(
            sites.values).max()  # a site counts as measured in a sample if any of its glycoforms was seen there
        if min_samples:
            df = df[sites.map(seen.mean(axis = 1) >= min_samples).values].reset_index(drop = True)
            sites = pd.Series([split_glycoform_id(k)[0] for k in df.iloc[:, 0]])
        protect = pd.DataFrame(~seen.loc[sites.values].to_numpy(), index = df.index, columns = df.columns[
            1:])  # every glycoform of a site that was never identified in a sample is structurally missing, not below detection
    split = [group1, group2] if experiment == "diff" else [[df.columns[i + 1] for i, x in enumerate(group1) if x == g] for g in sorted(set(group1))]
    # Outliers are capped on each sample's shares, since the raw values also carry how much material a sample had; a spare copy of a glycan,
    # which is dropped below, stays out of the totals, so that listing a glycan twice still changes nothing
    unseen = np.column_stack([(df[g].fillna(0) == 0).all(axis = 1) for g in split if g]).any(axis = 1)
    names = df.iloc[:, 0]
    df = replace_outliers_winsorization(df, relative = ~(unseen & names.isin(names[~unseen]).to_numpy()))
    df, floored, detected = impute_and_normalize(df, split, impute = impute, min_samples = min_samples, protect = protect, circadian = circadian,
                                                 random_state = random_state, return_masks = True)
    # A feature without any detection in a whole group holds a floor there, which is no measurement: in the log-ratio reference it shifted every
    # feature of the samples it floors, so it stays out of the reference (and gets a detection test from the callers, through attrs['absent'])
    absent = floored.any(axis = 1).to_numpy() & (not (glycoproteomics and motifs))
    # A glycan given more than once is averaged after the transform, so a floored copy next to measured ones put the group it floors ~11 log2 low
    # with no spread (the remaining false calls of split replicates); it carries no measurement and is left out
    copies = df.iloc[:, 0]
    spare = absent & copies.isin(copies[~absent]).to_numpy()
    if spare.any():
        df, floored, detected, absent = df[~spare].reset_index(drop = True), floored[~spare].reset_index(drop = True), detected[~spare].reset_index(drop = True), absent[~spare]
    reference = df.index[~absent].tolist() if absent.any() and not absent.all() else None
    absent_rows, constant, seen_all = None, [], None
    df_org = df.copy(deep = True)
    if transform is None:
        transform = "CLR" if glycoproteomics or monte_carlo or motifs else "ALR" if _mostly_N(df.iloc[:, 0]) else "CLR"  # Monte Carlo samples CLR-transformed instances (estimate_technical_variance)
    if transform not in ("ALR", "CLR", "Nothing"):
        raise ValueError("Only ALR and CLR are valid transforms for now.")
    if monte_carlo and transform != "CLR":
        raise ValueError(f"monte_carlo samples CLR-transformed instances (estimate_technical_variance), so it needs transform = 'CLR' or None, not {transform!r}.")
    if motifs or glycoproteomics:
        pass  # both cases overwrite df below with their own transform, so running the run-wide one here only pays for ALR's O(features) Procrustes search and, for glycoproteomics, would close over a simplex that does not exist
    elif transform == "ALR":
        rows = len(df)
        df = get_additive_logratio_transformation(df, df.columns[1:].tolist() if experiment == "anova" else group1,
                                                  group2, paired = paired, gamma = 0, custom_scale = custom_scale,
                                                  random_state = random_state, reference = reference)
        transform = "ALR" if len(df) < rows else "CLR"  # it switches to CLR when no reference qualifies; ALR drops the reference row
    elif transform == "CLR":
        if monte_carlo:
            df = GlycoDataFrame(pd.concat([df.iloc[:, 0], estimate_technical_variance(df.iloc[:, 1:], group1, group2,
                                                                                      gamma = gamma,
                                                                                      custom_scale = custom_scale,
                                                                                      random_state = random_state, reference = reference)],
                                          axis = 1),
                                contrasts = getattr(df, '_contrasts', {}), paired = paired,
                                name = getattr(df, '_glyco_name', ''))
        else:
            # Assigned as arrays: the labels already match, and a frame value is realigned column by column, which dominated this branch on wide cohorts
            df.iloc[:, 1:] = (df.iloc[:, 1:] + 0.0000001).to_numpy()
            clr_group1 = (group1 + group2) if paired else group1
            df.iloc[:, 1:] = clr_transformation(df.iloc[:, 1:],
                                                clr_group1 if experiment == "diff" else df.columns[1:].tolist(),
                                                [] if paired else group2, gamma = 0,
                                                custom_scale = 0 if paired else custom_scale,
                                                random_state = random_state, reference = reference).to_numpy()
    if motifs and not glycoproteomics:
        # Motif extraction and quantification; with floored glycans the detection of each motif is quantified in the same pass
        if absent.any():
            samples = df_org.columns[1:]
            # A glycan without detection in a whole group counts only where it was measured, in every group: its floor read as 0 next to imputations
            # of the same glycan in the other group, so a glycan seen in few samples made its motifs differ between any two groups (~20 calls per random split)
            df_org.iloc[:, 1:] = df_org.iloc[:, 1:].mask(absent[:, None] & ~detected.to_numpy(), 0.0)
            seen = detected.astype(float).set_axis([f'\x00{c}' for c in samples], axis = 1)
            per_glycan = df_org[samples].to_numpy(dtype = float)
            both, counts = quantify_motifs(pd.concat([df_org, seen], axis = 1), feature_set = feature_set, custom_motifs = custom_motifs, return_counts = True)
            df_org, detected = both[samples], both[seen.columns].set_axis(samples, axis = 1) > 0
            absent = np.logical_or.reduce([(df_org[g] == 0).all(axis = 1).to_numpy() for g in split if len(g)])
            reference = df_org.index[~absent].tolist() if absent.any() and not absent.all() else None
            absent_rows, seen_all = (detected[absent], detected) if absent.any() else (None, None)
        else:
            per_glycan = df_org.iloc[:, 1:].to_numpy(dtype = float)
            df_org, counts = quantify_motifs(df_org, feature_set = feature_set, custom_motifs = custom_motifs, return_counts = True)
        constant = _constant_motifs(counts)
        # Re-normalization
        scale = 100 / df_org.sum(axis = 0).to_numpy()
        df_org = df_org.apply(lambda col: col / col.sum() * 100, axis = 0)
        if motif_dag:
            df_org.attrs['motif_dag'] = get_motif_dag(df_org.index.tolist(), carriers = counts)
            df_org.attrs['motif_parts'] = {p: (labels, (m @ per_glycan) * scale) for p, (labels, m) in get_motif_atoms(df_org.attrs['motif_dag'], counts[[c for c in counts.columns if c in df_org.index]]).items()}
        df = df_org + 0.0000001
        if monte_carlo:
            df = estimate_technical_variance(df, group1, group2, gamma = gamma, custom_scale = custom_scale, random_state = random_state, reference = reference).set_axis(df.index)
        elif transform == "CLR":
            df = clr_transformation(df, (
                (group1 + group2) if paired else group1) if experiment == "diff" else df.columns.tolist(),
                                    [] if paired else group2,
                                    gamma = 0, custom_scale = 0 if paired else custom_scale,
                                    random_state = random_state, reference = reference)
            if motif_dag:
                # Motifs that contain one another are measured on the same glycans, so a mean over all motifs counts such a cluster as often as it has members. Each motif enters the
                # per-sample reference at 1 / sqrt(1 + its parents and children) instead, and a tenth of the median pulls the reference toward the bulk; motifs on their detection test stay out
                dag, ok = df_org.attrs['motif_dag'], ~absent if absent.any() else np.ones(len(df), bool)
                w = np.array([1 / np.sqrt(1 + dag.in_degree(m) + dag.out_degree(m)) if m in dag else 1.0 for m in df.index]) * ok
                df = df - w @ df.to_numpy() / w.sum()
                df = df - 0.1 * np.median(df.to_numpy()[ok], axis = 0)
        elif transform == "ALR":
            rows = len(df)
            df = get_additive_logratio_transformation(df.reset_index(), group1 if experiment == "diff" else df.columns.tolist(), group2, paired = paired, gamma = 0,
                                                      custom_scale = custom_scale, random_state = random_state,
                                                      reference = None if reference is None else np.flatnonzero(~absent).tolist())
            transform = "ALR" if len(df) < rows else "CLR"
            df = df.set_index(df.columns[0])
    else:
        if motifs:
            # Per-glycosite motifs (protein_site_motif) from the imputed glycoforms, which then compete within their site exactly as glycoforms do; structurally missing sites stay NaN
            site_of = [split_glycoform_id(g)[0] for g in df_org.iloc[:, 0]]
            df_org, counts = quantify_motifs(df_org, feature_set = feature_set, custom_motifs = custom_motifs, return_counts = True)
            constant = [f'{s}_{m}' for s, c in counts.groupby(site_of) for m in _constant_motifs(c)]
            df_org = df_org.rename_axis('motif').reset_index()
            df = df_org.copy()
        if absent.any():
            labels = df_org.iloc[:, 0].to_numpy()
            gone = pd.Series(absent).groupby(labels).all()
            seen_all = detected.set_axis(labels).groupby(level = 0).any()
            absent_rows = seen_all[gone]
        df = df.set_index(df.columns[0])
        df = df.groupby(df.index).sum() if glycoproteomics else df.groupby(
            df.index).mean()  # duplicate glycoproteomics rows are charge states/repeat identifications of one part, so they amalgamate by summation before closure
        df_org = df_org.set_index(df_org.columns[0])
        seen = detected.set_axis(df_org.index).groupby(level = 0).any() if glycoproteomics and not motifs else None  # which glycoforms were measured in which sample, before imputation; per-glycosite motifs have rows of their own
        df_org = df_org.groupby(df_org.index).sum() if glycoproteomics else df_org.groupby(df_org.index).mean()
        if glycoproteomics:
            # A glycoform's abundance does not include the glycoforms above it, so what admits the balances of motifs is the cumulative abundance at or above a composition: containment is then a set relation, and a parent's own part is its measured abundance
            sites = pd.Series([split_glycoform_id(k)[0] for k in df_org.index], index = df_org.index)
            keep = sites.groupby(sites).transform(
                'size') > 1  # a one-part subcomposition carries no log-ratio and would CLR to an all-zero row
            df_org, sites = df_org[keep], sites[keep]
            df_org = df_org.div(df_org.groupby(sites).transform(
                'sum')) * 100  # close within the glycosite: glycoforms compete for one site, glycoforms on different proteins do not
            gsets = [group1, group2] if experiment == "diff" and group2 else (
                [[c for c, x in zip(df_org.columns, group1) if x == g] for g in
                 sorted(set(group1))] if experiment == "anova" else [df_org.columns.tolist()])
            ok = pd.concat([df_org[g].notna().sum(axis = 1) >= 2 for g in gsets], axis = 1).all(axis = 1)
            if paired and group2:
                ok &= (df_org[group1].notna().values & df_org[group2].notna().values).sum(
                    axis = 1) >= 2  # a paired test needs complete pairs, which both groups being observed twice does not guarantee
            df_org, sites = df_org[ok], sites[
                ok]  # a group needs two measured samples before it has a variance; the closure above already ran over the observed cells only, so dropping here changes no site total
            if transform == "Nothing":
                df = df_org.copy()  # the within-site shares; the whole-sample shares mixed protein abundance and coverage into every glycoform
            else:
                cols = df_org.columns.tolist() if experiment == "anova" else ((group1 + group2) if paired else group1)
                grp2 = [] if (paired or experiment == "anova") else group2
                parts = []
                floored_parts = set() if absent_rows is None else set(absent_rows.index)
                for _, g in df_org.groupby(sites):
                    measured = [k for k in g.index if k not in floored_parts] or g.index.tolist()
                    # with 2-3 parts the geometric mean is dominated by the very feature being tested, so we pin the denominator to the site's dominant glycoform instead
                    ref = [g.loc[measured].mean(axis = 1).idxmax()] if len(g) < 4 else measured if len(measured) < len(g) else None
                    parts.append(clr_transformation(g + 0.0000001, cols, grp2, gamma = 0,
                                                    custom_scale = 0 if paired else custom_scale,
                                                    random_state = random_state, reference = ref))
                if not parts:
                    raise ValueError("No glycosite has two or more glycoforms measured in at least two samples per group, so there is no within-site log-ratio to test; run without glycoproteomics = True to compare the glycopeptides as whole-sample features.")
                df = pd.concat(parts).loc[df_org.index]
            if motif_dag:
                df_org.attrs['motif_dag'] = get_motif_dag(df_org.index.tolist()) if motifs else get_composition_dag(df_org.index.tolist())
                if not motifs:
                    # A part counts only the glycoforms measured in a sample: an imputed glycoform is a prediction without the spread of a measurement, and where whole groups were imputed (sites a knockout empties) the parts sat tight at a level of their own, which made most parents above a sparse glycoform redistribute under shuffled labels; a part with nothing measured in a sample is missing there
                    unmeasured = df_org.isna().to_numpy()
                    values = np.where(seen.reindex(index = df_org.index, columns = df_org.columns, fill_value = False).to_numpy(dtype = bool) | unmeasured, df_org.to_numpy(), 0)
                    place = {g: i for i, g in enumerate(df_org.index)}
                    df_org.attrs['motif_parts'] = {p: (labels, np.where(unmeasured[place[p]], np.nan, 1) * np.vstack([(lambda x: np.where(x > 0, x, np.nan))(np.nansum(values[[place[q] for q in qs]], axis = 0)) for qs in members])) for p, (labels, members) in get_composition_atoms(df_org.attrs['motif_dag']).items()}
    df_org.attrs['constant'] = constant  # motifs that get no test of their own
    df_org.attrs['scale_var'] = gamma ** 2 if transform != "Nothing" else 0  # the scale uncertainty of every sample's log-ratio, which the tests add to their variance instead of a random draw
    if absent_rows is not None:
        df_org.attrs['absent'] = absent_rows  # detection per sample of the features absent from a whole group
        if experiment == "anova" and not monte_carlo:  # the bound below which their undetected values lie: the lowest value detected in the sample (within the glycosite, for glycoforms), on the transformed scale
            low = df.where(seen_all.reindex(index = df.index, columns = df.columns, fill_value = False).to_numpy(dtype = bool))
            low = low.groupby([split_glycoform_id(k)[0] for k in df.index]).transform('min') if glycoproteomics else pd.DataFrame(np.broadcast_to(low.min().to_numpy(), low.shape), index = low.index, columns = low.columns)
            df_org.attrs['censor'] = low.reindex(absent_rows.index)
    df_org.attrs['dataset'], df_org.attrs['provenance'] = prov
    df_org.attrs['transform'] = transform
    return df, df_org, group1, group2


def _constant_motifs(counts: pd.DataFrame # Glycans x motifs occurrence counts, as from annotate_dataset
                     ) -> list[str]: # Motifs on every glycan in the same number, whose abundance is the total signal by construction
    "Names the motifs that cannot change: their log-ratio only reads how the other motifs moved, so they get no test of their own, while they stay in the reference and in the decomposition"
    return counts.columns[(counts.nunique() == 1) & (counts.iloc[0] > 0)].tolist()


def _explained_by(names: list[str],  # The parent's contexts: the children covering each part of it, joined by ' & ', and 'own' for the part no child covers
                  shift: np.ndarray,  # Each context's change in share of the parent, in percentage points
                  top: int | None = 5,  # How many contexts to name, ordered by how far their share moved; None names every context
                  signed: bool = True  # Whether shift has a direction (second group minus first) or is the spread of the group means
                  ) -> str:  # Comma-separated contexts with their share change, plus a count of any not named
    "Names the contexts whose share of the parent moved furthest, since an exhaustive feature set gives broad parents hundreds of them; with two groups, the shifts of all contexts sum to zero where atoms split the parent"
    shown = np.argsort(-np.round(np.abs(np.nan_to_num(shift)), 9), kind = 'stable')  # (shifts equal but for float noise keep their order)
    n = len(shown) if top is None else top
    labels = [names[i] if not np.isfinite(shift[i]) else f'{names[i]} ({shift[i]:+.1f} pp)' if signed else f'{names[i]} ({shift[i]:.1f} pp)' for i in shown[:n]]
    return ', '.join(labels + ([f'+{len(shown) - n} more'] if len(shown) > n else []))


def _levene_pvalues(B: np.ndarray, # second group, features as rows and samples as columns; NaN where unmeasured
                    A: np.ndarray # first group, same layout
                    ) -> np.ndarray: # p-value per feature
    "Levene's test with the default median center: a one-way ANOVA on absolute deviations from the group medians, per row"
    U, V = np.abs(B - np.nanmedian(B, axis = 1, keepdims = True)), np.abs(A - np.nanmedian(A, axis = 1, keepdims = True))
    nu, nv = np.isfinite(U).sum(axis = 1), np.isfinite(V).sum(axis = 1)
    hiU, loU = np.where(np.isfinite(U), U, -np.inf).max(axis = 1), np.where(np.isfinite(U), U, np.inf).min(axis = 1)
    hiV, loV = np.where(np.isfinite(V), V, -np.inf).max(axis = 1), np.where(np.isfinite(V), V, np.inf).min(axis = 1)
    tol = 1e-9 * np.maximum(np.maximum(np.where(np.isfinite(B), np.abs(B), 0.0).max(axis = 1), np.where(np.isfinite(A), np.abs(A), 0.0).max(axis = 1)), 1.0)
    # deviations that are flat, or differ only by floating-point noise, make F infinite and p exactly 0: a spurious variance difference
    vary = ~(((hiU - loU) <= tol) & ((hiV - loV) <= tol)) & (nu > 1) & (nv > 1)
    pvals = np.ones(len(A))
    if vary.any() and A.shape[1] > 2 and B.shape[1] > 2:
        U, V, nu, nv = U[vary], V[vary], nu[vary], nv[vary]
        mu, mv, dfw = np.nanmean(U, axis = 1), np.nanmean(V, axis = 1), nu + nv - 2
        ssw = np.nansum((U - mu[:, None]) ** 2, axis = 1) + np.nansum((V - mv[:, None]) ** 2, axis = 1)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            pvals[vary] = fdtrc(1, dfw, nu * nv / (nu + nv) * (mu - mv) ** 2 / (ssw / dfw))
    return pvals


def _parent_parts(parent: np.ndarray, # The parent's abundance per sample
                  children: np.ndarray, # Its children's abundances, children x samples
                  atoms: tuple | None, # The parent's atoms (labels, atoms x samples), where structures were available to split it
                  kids: list[str] # Its children's names, in the order of children
                  ) -> tuple[np.ndarray, np.ndarray, list[str]]: # (parts outside the parent's own context, own context, names of those parts: the children covering each, joined by ' & ', without the glycosite children of one site share)
    "The parts of a parent: its occurrences split by the children covering them, which sum to the parent; without structures (per-glycosite motifs), parent minus children, which overlapping children can overshoot"
    short = {k: split_glycoform_id(k)[1] for k in kids} if all(GLYCOFORM_ID.fullmatch(k) for k in kids) and len({split_glycoform_id(k)[0] for k in kids}) == 1 else {}
    if atoms is None:
        return children, parent - children.sum(axis = 0), [short.get(k, k) for k in kids]
    labels, m = atoms
    return m[[i for i, k in enumerate(labels) if k]], m[labels.index(())] if () in labels else np.zeros(m.shape[1]), [' & '.join(short.get(c, c) for c in k) for k in labels if k]


def _decomposition_columns(rows: dict[str, tuple], # parent motif to (explained by, residual p-value, residual effect size, redistribution p-value, own share, share shift, and context_terms where the contexts are tested too)
                           motifs: list[str], # motifs in the row order of the results table
                           alpha: float # significance threshold of the corrections
                           ) -> dict[str, list]: # the decomposition columns of a results table
    "Corrects residual and redistribution p-values, each as its own, much smaller family, since they answer different questions than the marginals. A parent's test of all its parts at once and its contexts go in as one p-value: the variances of the contexts share one prior over the table, each parent gets one weighted Simes over them, and a Cauchy combination, which holds whatever their dependence, joins it with the test of all parts"
    tested = [m for m, v in rows.items() if not np.isnan(v[1])]  # a purely inherited parent has no own context to test, and one whose own context is too rare in a group is untested: neither has a residual p-value, and neither enters the family
    cp = dict(zip(tested, correct_multiple_testing([rows[m][1] for m in tested], alpha)[0])) if tested else {}
    raw = {m: v[3] for m, v in rows.items()}
    terms = {m: v[6] for m, v in rows.items() if len(v) > 6 and len(v[6])}
    if terms:
        table = np.vstack(list(terms.values()))
        tested = np.isfinite(table[:, 0])
        pvals = np.ones(len(table))  # a context that cannot be tested holds its weight: a change a parent's measurements cannot show is no evidence
        if tested.any():
            s2, dfp = moderated_variance(table[tested, 1] / table[tested, 2], df_resid = table[tested, 2])
            pvals[tested] = fdtrc(table[tested, 3], dfp, table[tested, 0] / s2)
        by_parent = np.split(pvals, np.cumsum([len(t) for t in terms.values()])[:-1])
        for (m, t), p in zip(terms.items(), by_parent):
            order = np.argsort(p)
            simes = min(1.0, np.min(p[order] / (np.cumsum(t[order, 4]) / t[:, 4].sum())))
            raw[m] = simes if np.isnan(raw[m]) else np.arctan2(1, np.mean(1 / np.tan(np.pi * np.clip([raw[m], simes], 1e-300, 1 - 1e-12)))) / np.pi
    bk = [m for m in rows if not np.isnan(raw[m])]
    bp = dict(zip(bk, correct_multiple_testing([raw[m] for m in bk], alpha)[0])) if bk else {}
    return {'Explained by': [rows[m][0] if m in rows else '' for m in motifs], 'Redistribution p-val': [bp.get(m, np.nan) for m in motifs],
            'Residual p-val': [cp.get(m, np.nan) for m in motifs], 'Residual effect size': [rows[m][2] if m in rows else np.nan for m in motifs],
            'Own share': [rows[m][4] if m in rows else np.nan for m in motifs], 'Share shift': [rows[m][5] if m in rows else np.nan for m in motifs]}


@_abundance_input('df')
def get_pvals_motifs(
        df: pd.DataFrame | str | Path,  # Input dataframe, filepath (.csv/.xlsx), or shipped dataset name
        label_col_name: str = 'target',  # Column name for labels
        zscores: bool = True,  # Whether data are z-scores
        thresh: float = 1.645,  # Threshold to separate positive/negative
        sorting: bool = True,  # Sort p-value dataframe
        feature_set: str | list[str] = ['exhaustive'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        multiple_samples: bool = False,  # Multiple samples with glycan columns
        motifs: pd.DataFrame | None = None,  # Modified motif_list
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        learn: int = 0,  # At most how many motifs to add to the table beyond the listed ones, 0 for none: one glyco-regex per binding determinant, searched on half the glycans and tested, like every listed motif, on the other half, so asking for three can well give one or none
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        moderate_variance: bool = True,  # Empirical-Bayes variance moderation, with the containment DAG as the prior neighborhood
        top_explained: int | None = 5  # How many contexts to name in 'Explained by', those whose share of the parent moved most; None names all of them
) -> GlycoDataFrame:  # DataFrame with p-values, FDR-corrected p-values, significance, Cohen's d effect sizes, and equivalence p-values for glycan motifs, and the decomposition of every parent motif, as in get_differential_expression
    "Identifies significantly enriched glycan motifs using a moderated t-test with FDR correction (DAG-grouped with grouped_BH) and Cohen's d effect size calculation, comparing samples above/below threshold, and decomposes every parent motif into its contexts"
    in_name = getattr(df, '_glyco_name', '')
    glycan_col_name = GlycoDataFrame(df)._glycan_col or df.columns[0]
    if not multiple_samples and label_col_name not in df.columns:
        raise ValueError(
            f"No column '{label_col_name}' in the input; set label_col_name to the name of your label column (available: {', '.join(map(str, df.columns))}), or set multiple_samples = True if every column after the glycans is a sample.")
    # Reformat to allow for proper annotation in all samples
    df = df.copy()
    value_cols = [c for c in df.columns if c != glycan_col_name] if multiple_samples else [label_col_name]
    if not zscores:
        df[value_cols] = (df[value_cols] - df[value_cols].mean()) / (df[value_cols].std() + 1e-6)
    if learn:
        vals = df[value_cols].to_numpy(dtype = float)
        n_obs = (~np.isnan(vals)).sum(axis = 1)
        ok = np.flatnonzero(n_obs > 0)
        # the search gets half the glycans, the test the other half: a motif chosen for fitting these values cannot be tested on the values that chose it
        learned, rest = _learn_motifs(df[glycan_col_name].to_numpy()[ok].tolist(), (np.nansum(vals, axis = 1) / np.maximum(n_obs, 1))[ok], top = learn)
        custom_motifs = ([custom_motifs] if isinstance(custom_motifs, str) else list(custom_motifs)) + learned
        feature_set = ([feature_set] if isinstance(feature_set, str) else list(feature_set)) + ['custom']
        df = df.iloc[ok[rest]]
    if multiple_samples:
        df.columns = [glycan_col_name if c == glycan_col_name else label_col_name for c in df.columns]
    # Annotate glycan motifs in dataset
    df_motif = annotate_dataset(df[glycan_col_name].values.tolist(),
                                motifs = motifs, feature_set = feature_set, condense = True,
                                custom_motifs = custom_motifs)
    # Motifs with identical presence across all glycans are one hypothesis, not several, and would otherwise inflate their own family during correction
    df_motif = deduplicate_motifs(df_motif.T).T
    # Observations index into the motif matrix, which is only expanded for a block of motifs or one parent at a time: all of glycan_binding (1,572 glycans, 1,020 motifs) at once took 7 GB when every glycan-sample pair was an observation
    motif_names = df_motif.columns.tolist()
    M = df_motif.values.astype(np.float32).T  # motif counts are small integers and exact in float32
    # One observation per glycan: a motif count is a property of the glycan and the same in every sample or row it was measured in, which would otherwise be pseudo-replicates of it
    vals = df.set_index(glycan_col_name).values.astype(float) if multiple_samples else df[[label_col_name]].values.astype(float)
    n_obs = (~np.isnan(vals)).sum(axis = 1)
    per_row = np.where(n_obs > 0, np.nansum(vals, axis = 1) / np.maximum(n_obs, 1), np.nan)
    first, inv = np.unique(df[glycan_col_name].to_numpy(), return_index = True, return_inverse = True)[1:]
    meas = np.isfinite(per_row)
    counts = np.bincount(inv[meas], minlength = len(first))
    glycan_of = first[counts > 0]
    labels = np.bincount(inv[meas], weights = per_row[meas], minlength = len(first))[counts > 0] / counts[counts > 0]
    # Divide the glycans into those above the threshold and those below, and compare the motif counts themselves: weighting a count by the value that defines the groups makes every common motif look enriched
    pos, neg = labels > thresh, labels <= thresh
    na, nb = int(neg.sum()), int(pos.sum())
    if not na + nb:
        raise ValueError("The input holds no measured value, so there is nothing to compare; every sample or label is missing.")
    size = max(1, 2 ** 22 // (na + nb))

    def blocks(idx):  # the motifs of idx in blocks of about 32 MB: (their indices, their counts in the glycans above the threshold, and in those below)
        for b in (idx[i:i + size] for i in range(0, len(idx), size)):
            yield b, np.take(M[b], glycan_of[pos], axis = 1).astype(float), np.take(M[b], glycan_of[neg], axis = 1).astype(float)

    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(na + nb)
    dag = get_motif_dag(motif_names, carriers = df_motif)  # the decomposition reads it too, whatever the correction and the moderation
    # Test statistical enrichment for motifs in above vs below
    live, ttests, effect_sizes = np.zeros(len(motif_names), dtype = bool), np.ones(len(motif_names)), np.zeros(len(motif_names))
    ss, est = np.zeros(len(motif_names)), np.zeros(len(motif_names))
    for b, B, A in blocks(np.arange(len(motif_names))):
        va, vb = A.var(axis = 1, ddof = 1), B.var(axis = 1, ddof = 1)
        # a motif every glycan of one group carries and no glycan of the other has no variance within either group, and the moderated test is what gives it its prior one
        live[b] = ok = (va > 1e-12) | (vb > 1e-12) | (np.abs(B.mean(axis = 1) - A.mean(axis = 1)) > 1e-12)
        if ok.any():
            b, B, A = b[ok], B[ok], A[ok]
            ss[b], est[b] = (na - 1) * va[ok] + (nb - 1) * vb[ok], B.mean(axis = 1) - A.mean(axis = 1)
            effect_sizes[b] = cohen_d(B, A, paired = False)[0]
    if moderate_variance and live.sum() > 1 and na > 1 and nb > 1:
        # Shrinking each motif's variance toward its containment neighborhood stabilizes the many rare motifs an exhaustive feature set produces
        ttests[live] = _moderated_test(ss[live] / (na + nb - 2), na + nb - 2, est = est[live], var = 1 / na + 1 / nb, neighbors = dag_neighbors([m for m, k in zip(motif_names, live) if k], dag))[0]
    else:
        for b, B, A in blocks(np.flatnonzero(live)):
            ttests[b] = _ttest_pvalue(B, A)
    ttests = [1.0 if not np.isfinite(p) else float(p) for p in ttests]
    equivalence_pvals = np.full(len(motif_names), np.nan)
    todo = (np.array(ttests) > alpha) & live
    if todo.any() and na > 1 and nb > 1:
        for b, B, A in blocks(np.flatnonzero(todo)):
            equivalence_pvals[b] = get_equivalence_test(A, B, paired = False)
        valid = ~np.isnan(equivalence_pvals)
        equivalence_pvals[valid] = correct_multiple_testing(equivalence_pvals[valid], alpha)[0]
    equivalence_pvals[np.isnan(equivalence_pvals)] = 1.0
    # Multiple testing correction
    if grouped_BH:
        grouped_motifs, grouped_pvals = select_grouping(pd.DataFrame(index = motif_names), pd.DataFrame(index = motif_names), motif_names, ttests, grouped_BH = True, dag = dag)  # grouped_BH always builds the DAG, and its branch of select_grouping reads only names and p-values
        corrpvals, significance_dict = TST_grouped_benjamini_hochberg(grouped_motifs, grouped_pvals, alpha)
        ttests_corr = [max(corrpvals[m], ttests[i]) for i, m in enumerate(motif_names)]
        significance = [significance_dict[m] for m in motif_names]
    else:
        ttests_corr, significance = correct_multiple_testing(ttests, alpha)
    rows = {}
    if dag is not None:
        # A parent's count in a glycan is its children's counts plus whatever sits in a context no child covers, so the decomposition the differential functions report is available here too
        seen, at = np.unique(glycan_of, return_inverse = True)
        F, at_pos, at_neg, atoms = M[:, seen], at[pos], at[neg], get_motif_atoms(dag, df_motif)
        idx = {m: i for i, m in enumerate(motif_names)}
        for p in [m for m in motif_names if m in dag and dag.out_degree(m)]:
            kids = [c for c in dag.successors(p) if c in idx]
            kv = F[[idx[c] for c in kids]].astype(np.float64)  # promotes resid, parts, and bal below back to double, since F only stores counts
            others, resid, names = _parent_parts(F[idx[p]].astype(np.float64), kv, (atoms[p][0], atoms[p][1][:, seen]) if p in atoms else None, kids)
            usable = resid > 1e-6
            parts = np.vstack([others, np.where(usable, resid, np.nan)])
            parts = parts[(parts > 1e-6).any(
                axis = 1)]  # a part that never occurs is not in the sub-composition and cannot redistribute
            with np.errstate(invalid = 'ignore', divide = 'ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                shares = np.vstack([others, resid]) / (others.sum(axis = 0) + resid)
                shift = ((np.nanmean(shares[:, at_pos], axis = 1) - np.nanmean(shares[:, at_neg], axis = 1)) * 100)[:len(names) + int(usable.any())]  # a parent without an own context in any sample has no own share to move
                stats = (np.nanmean((np.where(usable, resid, 0.0) / (others.sum(axis = 0) + resid))[at]), np.nanmax(np.abs(shift)))
            # The parts sum to the parent, so subtracting one part gives the additive logratio of a genuine sub-composition
            # A balance is only defined in a glycan where every part was measured; leaving the NaN in makes that row's std NaN, so the residual direction silently drops out of the very test it belongs to
            cols_b = np.where(~np.isnan(parts).any(axis = 0)[at])[0]
            bal = np.log2(parts + 0.0000001)[:, at[cols_b]]
            bal = bal[1:] - bal[0] if len(bal) > 1 else bal[:0]
            bal = bal[bal.std(axis = 1, ddof = 1) > 1e-9] if len(bal) and len(cols_b) > 1 else bal[:0]
            bp_i, bn_i = np.where(pos[cols_b])[0], np.where(neg[cols_b])[0]
            bal_p = hotellings_t2(bal[:, bn_i].T, bal[:, bp_i].T)[1] if 0 < len(bal) < min(len(bp_i), len(bn_i)) else np.nan
            explained = _explained_by((names + ['own'])[:len(shift)], shift, top = top_explained)
            okp, okn = usable[at_pos], usable[at_neg]
            if okp.sum() < 2 or okn.sum() < 2:
                rows[p] = (explained, np.nan, np.nan, bal_p, *stats)  # a parent that occurs only inside its children is purely inherited (Own share 0), and one whose own context is too rare in a group is untested: neither has a residual test
                continue
            r = np.log2(np.maximum(resid, 0.0000001))
            rows[p] = (explained, _ttest_pvalue(r[at_pos][okp], r[at_neg][okn]),
                       cohen_d(r[at_pos][okp], r[at_neg][okn])[0], bal_p, *stats)
    out = GlycoDataFrame(pd.DataFrame({
        'motif': motif_names,
        'pval': ttests,
        'corr_pval': ttests_corr,
        'significant': significance,
        'effect_size': effect_sizes,
        'equivalence_pval': equivalence_pvals,
        **_decomposition_columns(rows, motif_names, alpha)
    }), name = in_name)
    out['significant'] = out['significant'].astype('bool')
    if sorting:
        out['abs_effect_size'] = out['effect_size'].abs()
        out = out.sort_values(by = ['abs_effect_size', 'corr_pval', 'pval'], ascending = [False, True, True])
        out = out.drop('abs_effect_size', axis = 1)
    out.attrs.update({'alpha': alpha, 'n': na + nb,
                      'test': "moderated t-test" if moderate_variance else "Welch's t-test"})
    return out


def get_representative_substructures(
        enrichment_df: pd.DataFrame  # Output from get_pvals_motifs
) -> list[str]:  # Up to 10 minimal glycans containing enriched motifs
    "Constructs minimal glycan structures that represent significantly enriched motifs by optimizing for motif content while minimizing structure size using subgraph isomorphism"
    glycans = sorted(set(loader.df_species.glycan))
    # Only consider motifs that are significantly enriched
    filtered_df = (enrichment_df[enrichment_df.significant] if 'significant' in enrichment_df else
                   enrichment_df[enrichment_df.corr_pval < 0.05]).reset_index(drop = True)
    if filtered_df.empty:
        return []
    log_pvals = -np.log10(np.maximum(filtered_df.pval.values.astype(float), 1e-300))  # an underflowed p-value of exactly 0 makes max_log_pval infinite and every weight inf/inf, i.e. nan
    max_log_pval = np.max(log_pvals) or 1
    weights = log_pvals / max_log_pval
    motifs = filtered_df.motif.values.tolist()
    weight_of = dict(zip(motifs, weights))
    # A parent motif is present in every glycan its children are, so scoring both counts one piece of evidence twice
    dag = get_motif_dag(motifs)
    descendants = {m: nx.descendants(dag, m) for m in dag}
    # Rows carry motif labels, not sequences, so they need the same resolution get_motif_dag applies to them above
    gmotifs = {}
    for m in motifs:
        s, sp = _motif_sequence(m)
        if s.startswith('r'):
            gmotifs[m] = (s, [])  # subgraph_isomorphism routes a glyco-regex to the regex engine itself
            continue
        try:
            gmotifs[m] = (_glycan_graph(s, termini = 'provided', termini_list = sp), sp)
        except Exception:
            continue  # non-structural features (graph/chemical/size_branch) cannot be searched for in a sequence
    motif_scores, size = [], {}
    for k in glycans:
        ggraph = _glycan_graph(k, termini = 'calc')
        hit = {m for m, (p, sp) in gmotifs.items() if subgraph_isomorphism(ggraph, p, termini_list = sp)}
        motif_scores.append(sum(weight_of[m] for m in hit if not (descendants.get(m, set()) & hit)))
        size[k] = len(ggraph)  # residues and linkages; the string length made a Neu5Gc twice the size of a Fuc
    # For each glycan, get their motif score, normalized by glycan size
    length_scores = [size[g] for g in glycans]
    combined_scores = np.divide(motif_scores, length_scores)
    df_score = pd.DataFrame({'glycan': glycans, 'motif_score': motif_scores, 'length_score': length_scores,
                             'combined_score': combined_scores})
    df_score = df_score.sort_values(by = 'combined_score', ascending = False)
    # Take the 10 glycans with the highest score
    rep_motifs = df_score.glycan.values.tolist()[:10]
    rep_motifs.sort(key = size.get)
    # Make sure that the list only contains the minimum number of representative glycans
    return [k for k in rep_motifs if sum(subgraph_isomorphism(j, k) for j in rep_motifs) <= 1]


def _features_as_rows(df: pd.DataFrame | str | Path, # abundance table, file path, or shipped dataset name, with glycans as rows or as columns
                      index_col: str # column holding the glycans
                      ) -> pd.DataFrame: # glycans (or other features) as index, samples as columns, missing values as 0
    "Reads the input of get_heatmap and get_distance_matrix"
    if isinstance(df, (str, Path)):
        df = read_abundances(df)
    gcol = index_col if index_col in df.columns else GlycoDataFrame(df)._glycan_col
    set_idx = bool(gcol) or isinstance(df.iloc[0, 0], str)
    if set_idx:
        df = df.set_index(gcol or df.columns[0])
    # Glycans as columns get transposed; a feature column lifted into the index is otherwise trusted, since compositions carry no linkages to recognize them by, and a named glycan column always is, since sample names can hold brackets too ('Hexa (or HA) Li')
    if not gcol and (sum(isinstance(c, str) and '(' in c for c in df.columns) > sum(isinstance(k, str) and '(' in k for k in df.index) or (
            not set_idx and (not isinstance(df.index[0], str) or '(' not in df.index[0]))):
        df = df.T
    return df.fillna(0)


def get_heatmap(
        df: pd.DataFrame | str | Path,  # Input dataframe or filepath (.csv/.xlsx)
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        transform: str = '',  # Transform data before plotting
        datatype: str = 'response',  # Data type: 'response' for quantitative values or 'presence' for presence/absence
        rarity_filter: float = 0.05,  # Min proportion for non-zero values
        filepath: str | Path = '',  # Path to save plot
        index_col: str = 'glycan',  # Column to use as index
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        return_plot: bool = False,  # Return the viscose figure, the column names, and the transformed dataframe instead of showing or saving
        show_all: bool = False,  # Show all tick labels
        title: str | None = None,  # Plot title; None for none, as before
        dist_func: str | Callable | None = None,  # scipy.spatial.distance metric name or callable on two vectors to cluster rows and columns with; None keeps the default euclidean
        interactive: bool = False,  # An SVG file, and the heatmap inline in a notebook, answer the mouse: each cell's glycan, sample, and value, and a glycan's or sample's cells lit up from its label
        **kwargs: Any  # Keyword args passed to viscose.clustermap: figsize, palette, cmap, vmin, vmax, center, method, metric, row_cluster, col_cluster, row_linkage, col_linkage, xticklabels, yticklabels, colorbar, colorbar_label, subtitle, glyphs (default 'glycan', rows drawn as SNFGs; False for text), highlight (glycans, motifs, or samples whose cells stay in full shade while the rest recede)
) -> tuple[Any, list[str], pd.DataFrame] | None:  # None or (viscose figure, column names, transformed dataframe) if return_plot=True
    "Creates hierarchically clustered heatmap visualization of glycan/motif abundances"
    check_kwargs(kwargs, 'get_heatmap', ('figsize', 'palette', 'cmap', 'vmin', 'vmax', 'center', 'method', 'metric', 'row_cluster', 'col_cluster',
                                         'row_linkage', 'col_linkage', 'xticklabels', 'yticklabels', 'colorbar', 'colorbar_label', 'subtitle', 'glyphs',
                                         'highlight'))
    df = _features_as_rows(df, index_col)
    if transform:
        df = df[(df > 0).sum(axis = 1) >= np.max([np.round(rarity_filter * df.shape[1]), 1])]
        df = df.replace(0, 1e-6)
    if motifs:
        if list(np.atleast_1d(feature_set)) == ['custom'] and len(np.atleast_1d(custom_motifs)) < 2:
            raise ValueError("A heatmap needs to have at least two motifs.")
        if datatype == 'response':
            df = quantify_motifs(df, glycans = df.index.tolist(), feature_set = feature_set,
                                 custom_motifs = custom_motifs)
        elif datatype == 'presence':
            # Count glycan motifs and remove rare motifs from the result
            df_motif = annotate_dataset(df.index.tolist(), feature_set = feature_set, condense = True,
                                        custom_motifs = custom_motifs)
            df_motif = df_motif.replace(0, np.nan).dropna(
                thresh = np.max([np.round(rarity_filter * df_motif.shape[0]), 1]), axis = 1)
            df = df_motif.T.fillna(0) @ df
            df = deduplicate_motifs(df.apply(lambda col: col / col.sum()))
    # Quantify on raw abundances and transform the motif composition, as get_pca/preprocess_data do
    if transform == "CLR":
        df = clr_transformation(df + 1e-7, [], [], gamma = 0)
    elif transform == "ALR":
        df = get_additive_logratio_transformation(df.reset_index(), df.columns.tolist(), [], paired = False, gamma = 0)
        df = df.set_index(df.columns[0])
    df = df.dropna(axis = 1)
    df = df.loc[df.ne(0).any(axis = 1)]  # a glycan measured in no sample has no profile, and cosine, correlation, Bray-Curtis, and Jensen-Shannon are undefined on it
    signed = (df < 0).any().any()
    if not signed:
        df /= df.sum()
        df *= 100
    # Cluster the abundances: viscose builds scipy's trees and orders their leaves optimally, and calls a scipy metric it lacks pair by pair
    if dist_func is not None:
        if isinstance(dist_func, str) and dist_func not in vc.figure.METRICS:
            from scipy.spatial import distance
            if not callable(getattr(distance, dist_func, None)):
                raise ValueError(f"dist_func = '{dist_func}' is not a scipy.spatial.distance metric.")
            dist_func = getattr(distance, dist_func)
        kwargs = {**kwargs, 'metric': dist_func}
    # Signed values (CLR, ALR) diverge from 0; everything else is a magnitude; rows naming glycans or motifs are drawn as SNFGs
    kwargs = {'figsize': (10, 10), 'cmap': 'diverging' if signed else 'sequential', 'glyphs': 'glycan', **kwargs}
    fig, _ = vc.clustermap(df, show_all = show_all, xlabel = 'Samples', ylabel = 'Glycans' if not motifs else 'Motifs',
                           title = '' if title is None else title, **kwargs)
    if return_plot:
        return fig, df.columns.tolist(), df
    finish(fig, filepath = filepath, interactive = interactive)


def get_distance_matrix(
        df: pd.DataFrame | str | Path,  # Input dataframe or filepath (.csv/.tsv/.xlsx), glycans as rows and samples as columns
        dist_func: str | Callable[[list, list], float] = 'euclidean',  # scipy.spatial.distance metric name or callable on two lists; euclidean on CLR data is the Aitchison distance
        compare: str = 'samples',  # What to compare pairwise: 'samples' or 'features' (glycans/motifs)
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = 'CLR',  # Transform data before comparing: 'CLR', 'ALR', or None
        index_col: str = 'glycan'  # Column to use as index
) -> pd.DataFrame:  # Square distance matrix, e.g., for dendrogram_from_distance
    "Calculates pairwise distances between samples or glycans/motifs from an abundance dataframe, with optional motif quantification and compositional transformation"
    from scipy.spatial import distance
    from glycowork.network.evolution import calculate_distance_matrix
    if compare not in ('samples', 'features'):
        raise ValueError(f"compare = '{compare}' is not supported; please use 'samples' or 'features'.")
    if transform not in ('CLR', 'ALR', '', None):
        raise ValueError(f"transform = '{transform}' is not supported; please use 'CLR', 'ALR', or None.")
    if isinstance(dist_func, str):
        if not callable(getattr(distance, dist_func, None)):
            raise ValueError(f"dist_func = '{dist_func}' is not a scipy.spatial.distance metric.")
        dist_func = getattr(distance, dist_func)
    df = _features_as_rows(df, index_col)
    if motifs:
        df = quantify_motifs(df, glycans = df.index.tolist(), feature_set = feature_set, custom_motifs = custom_motifs)
    # Quantify on raw abundances and transform the (motif) composition, as get_heatmap does
    if transform == "CLR":
        df = clr_transformation(df + 1e-7, [], [], gamma = 0)
    elif transform == "ALR":
        df = get_additive_logratio_transformation(df.reset_index(), df.columns.tolist(), [], paired = False, gamma = 0)
        df = df.set_index(df.columns[0])
    df = df if compare == 'features' else df.T
    return calculate_distance_matrix(dict(zip(df.index, df.values.tolist())), dist_func)


def plot_embeddings(
        glycans: list[str],  # List of IUPAC-condensed glycan sequences
        emb: dict[str, np.ndarray] | pd.DataFrame | None = None,  # Glycan embeddings dict/DataFrame; None embeds the glycans with the pretrained SweetNet
        label_list: list[Any] | None = None,  # Labels for coloring points
        shape_feature: str | None = None,  # Monosaccharide/bond for point shapes
        filepath: str | Path = '',  # Path to save plot
        alpha: float = 0.8,  # Point transparency
        palette: str | None = None,  # viscose palette ('aura', 'lumen', 'couture', 'poster'); None for the current default
        title: str | None = None,  # Plot title; None for none, as before
        interactive: bool = False,  # An SVG file, and the plot inline in a notebook, answer the mouse: each glycan by name, and the same glycan in every other interactive figure
        **kwargs: Any  # Keyword args passed to viscose's scatter: s, size, sizes, marker, edge
) -> None:
    "Visualizes learned glycan embeddings using t-SNE dimensionality reduction with optional group coloring"
    try:
        from sklearn.manifold import TSNE
    except ImportError as e:
        raise ImportError("plot_embeddings needs scikit-learn for its t-SNE: pip install scikit-learn") from e
    check_kwargs(kwargs, 'plot_embeddings', ('s', 'size', 'sizes', 'marker', 'edge'))
    idx = [i for i, g in enumerate(glycans) if '{' not in g]
    glycans = [glycans[i] for i in idx]
    if label_list is not None:
        label_list = [label_list[i] for i in idx]
    # Embed with the pretrained SweetNet, which embeds any sequence it is given, rather than looking glycans up in a stored table that a dataset update outgrows
    if emb is None:
        try:
            from glycowork.ml.inference import glycans_to_emb
            from glycowork.ml.models import prep_model
        except ImportError as e:
            raise ImportError("plot_embeddings embeds glycans with the pretrained SweetNet: pip install glycowork[ml]") from e
        embs = glycans_to_emb(glycans, prep_model('SweetNet', trained = True)).values
    else:
        embs = emb.iloc[idx].values if isinstance(emb, pd.DataFrame) else np.vstack([emb[g] for g in glycans])
    # Calculate t-SNE of embeddings
    n_samples = embs.shape[0]
    perplexity = min(30, n_samples - 1)
    embs = TSNE(random_state = 42, perplexity = perplexity,
                init = 'pca', learning_rate = 'auto').fit_transform(embs)
    # Plot the t-SNE
    markers = None
    if shape_feature is not None:
        markers = {shape_feature: "X", "Absent": "o"}
        shape_feature = [shape_feature if shape_feature in _sl(_glycan_graph(g)) else 'Absent' for g in glycans]  # whole monosaccharides and linkages: 'Gal' is not in GalNAc
    fig, ax = subplots(palette = palette)
    ax.scatter(embs[:, 0], embs[:, 1], hue = label_list, style = shape_feature, markers = markers, alpha = alpha, hue_label = 'Label',
               style_label = 'Feature', names = glycans, **kwargs)
    ax.set(xlabel = 'Dim1', ylabel = 'Dim2', title = '' if title is None else title)
    finish(fig, filepath = filepath, interactive = interactive)


def characterize_monosaccharide(
        sugar: str,  # Monosaccharide or linkage to analyze
        df: pd.DataFrame | None = None,  # DataFrame with glycan column 'glycan'; defaults to df_species
        mode: str = 'sugar',  # Analysis mode: 'sugar', 'bond', 'sugarbond'
        rank: str | None = None,  # Column name for group filtering
        focus: str | None = None,  # Row value for group filtering
        modifications: bool = False,  # Consider modified monosaccharides
        filepath: str | Path = '',  # Path to save plot
        thresh: int = 10,  # Minimum count threshold for inclusion
        title: str | None = None  # Plot title; None keeps the default, '' removes it
) -> None:
    "Analyzes connectivity and modification patterns of specified monosaccharides/linkages in glycan sequences"
    if mode not in ('sugar', 'bond', 'sugarbond'):
        raise ValueError(f"mode has to be 'sugar', 'bond', or 'sugarbond', got '{mode}'.")
    if modifications and mode == 'bond':
        print("Modifications currently only work in mode == 'sugar' and mode == 'sugarbond'; continuing without them.")
        modifications = False
    if (rank is None) != (focus is None):
        raise ValueError("rank and focus have to be given together: rank is the column to filter on (e.g., 'Kingdom'), focus the value to keep (e.g., 'Animalia').")
    if df is None:
        df = loader.df_species
    glycan_col_name = GlycoDataFrame(df)._glycan_col
    if rank is not None and focus is not None:
        df = df[df[rank] == focus]
    # Get all disaccharides by extracting adjacent pairs from graph structure
    pool_in_split = []
    for glycan in df[glycan_col_name].tolist():
        graph = _glycan_graph(glycan)
        node_labels = dict(zip(graph, _sl(graph)))
        for parent_mono in graph:
            if parent_mono % 2 == 0:
                for linkage in graph.succ[parent_mono]:
                    for child_mono in graph.succ[linkage]:
                        pool_in_split.append((node_labels[child_mono], node_labels[linkage], node_labels[parent_mono]))
    pool, sugars = [], []
    if mode == 'bond':
        # Get upstream monosaccharides for a specific linkage
        pool = [k[0] for k in pool_in_split if k[1] == sugar]
    elif mode in ['sugar', 'sugarbond']:
        for k in pool_in_split:
            # Get downstream monosaccharides or downstream linkages for a specific monosaccharide
            k0, k2 = k[0], k[2]
            if modifications and sugar in k0:
                sugars.append(k0)
                pool.append(k2 if mode == 'sugar' else k[1])
            elif k0 == sugar:
                pool.append(k2 if mode == 'sugar' else k[1])
    # Count objects in pool, filter by rarity, and calculate proportion
    cou = Counter(pool).most_common()
    filtered_items = [(item, count) for item, count in cou if count > thresh]
    cou_k, cou_v = zip(*filtered_items) if filtered_items else ((), ())
    if not pool:
        raise ValueError(f"'{sugar}' never occurs in mode = '{mode}' in this dataset; check the spelling (e.g., 'Neu5Ac' not 'NeuAc', 'a2-3' not 'alpha2-3') and that mode matches what you passed ('bond' expects a linkage, 'sugar'/'sugarbond' a monosaccharide).")
    cou_v = [v / len(pool) for v in cou_v]
    # Start plotting
    fig, axes = subplots(1, 2 if modifications else 1, figsize = (8, 4))
    a0, a1 = axes if modifications else (None, axes)
    if modifications:
        # Get counts and proportions for the input monosaccharide + its modifications
        cou2 = Counter(sugars).most_common()
        filtered_items = [(item, count) for item, count in cou2 if count > thresh]
        cou_k2, cou_v2 = zip(*filtered_items) if filtered_items else ((), ())
        cou_v2 = [v / len(sugars) for v in cou_v2]
        # Map the input monosaccharide + its modifications to colors
        palette = fig.pal.contrast(len(cou_k2))
        # Start linking downstream monosaccharides / linkages to the input monosaccharide + its modifications
        pos, cou_k_set, by_key = 2 if mode == 'sugar' else 1, set(cou_k), {}
        for k in pool_in_split:
            if k[pos] in cou_k_set:
                by_key.setdefault(k[0], []).append(k[pos])
        cou_stack = [[Counter(by_key.get(key, [])).get(item, 0) for key in cou_k2] for item in cou_k]
        if cou_stack and cou_k2:
            a1.stacked_bar(cou_k, cou_stack, colors = palette)
        a1.set_ylabel('Absolute Occurrence')
    else:
        a1.bar(cou_k, cou_v, color = 'a1')
        a1.set_ylabel('Relative Proportion')
    a1.set_title(f'{sugar} and variants are connected to')
    # Confusingly, this second plot block refers to the *first* plot, depicting the input monosaccharide + its modifications
    if modifications:
        a0.bar(cou_k2, cou_v2, color = palette)
        a0.set_ylabel('Relative Proportion')
        a0.set_title(f'Observed Modifications of {sugar}')
    fig.suptitle(f'Characterizing {sugar}' if title is None else title)
    finish(fig, filepath = filepath)


@_abundance_input('df')
def get_coverage(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1), abundances in columns
        filepath: str = '',  # Path to save plot
        title: str | None = None  # Plot title; None for none, as before
) -> None:
    "Visualizes glycan detection frequency across samples with intensity-based ordering"
    d = df.iloc[:, 1:]
    # arrange by mean intensity across all samples
    order = d.mean(axis = 1).sort_values().index
    # plot figure
    fig, ax = subplots()
    ax.heatmap(d.loc[order].replace(0, np.nan), d.columns, order, cmap = 'sequential', labels_right = False,
               colorbar = True, colorbar_label = 'Relative Intensity')
    ax.set(xlabel = 'Samples', ylabel = 'Glycan ID', title = '' if title is None else title)
    # save figure
    finish(fig, filepath = filepath)


@_abundance_input('df')
def get_pca(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1), abundances in columns
        groups: list[int] | pd.DataFrame | None = None,  # Group labels (e.g., [1,1,1,2,2,2,3,3,3]) or metadata DataFrame with 'id' column
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known', 'exhaustive'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        pc_x: int = 1,  # Principal component for x-axis
        pc_y: int = 2,  # Principal component for y-axis
        color: str | None = None,  # Column in metadata for color grouping; recommended to be categorical
        shape: str | None = None,  # Column in metadata for shape grouping; recommended to be categorical
        size: str | None = None,  # Column in metadata for point size control; recommended to be scalar
        filepath: str | Path = '',  # Path to save plot
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"
        rarity_filter: float = 0.05,  # Min proportion for non-zero values
        eigenvalues: bool = False, # Plot the explained variance as a separate subplot
        title: str | None = None,  # Plot title; None for none, as before
        interactive: bool = False  # An SVG file, and the plot inline in a notebook, answer the mouse: each sample's name, group, and place, and the same sample in every other interactive figure
) -> None:
    "Performs PCA on glycan/motif abundance data with group-based visualization"
    df = df.fillna(0)
    if groups is None and isinstance(df, GlycoDataFrame) and df._contrasts:
        groups = list(df.groups)
        df = df[[df._glycan_col or df.columns[0]] + [c for c in df.columns if c in df._contrasts]]  # the labels only cover the contrast columns, and X pairs them with columns by position
    if isinstance(groups, list) and len(groups) > df.shape[1] - 1:
        raise ValueError(f"{len(groups)} group labels were given for {df.shape[1] - 1} sample columns; pass one label per sample column, in column order.")
    if transform:
        df = df[(df.iloc[:, 1:] > 0).sum(axis = 1) >= np.max([np.round(rarity_filter * (df.shape[1] - 1)), 1])].reset_index(drop = True)
        df.iloc[:, 1:] = df.iloc[:, 1:].replace(0, 1e-6)
    if not motifs and transform == "ALR":
        df = get_additive_logratio_transformation(df, df.columns.tolist()[1:], [], paired = False, gamma = 0)
    elif not motifs and transform == "CLR":
        df.iloc[:, 1:] = clr_transformation(df.iloc[:, 1:], [], [], gamma = 0)
    if motifs:
        # Motif extraction and quantification
        raw = quantify_motifs(df, feature_set = feature_set, custom_motifs = custom_motifs)
        if transform == "CLR":
            raw = clr_transformation(raw + 1e-7, raw.columns.tolist(), [], gamma = 0)
        elif transform == "ALR":
            # ALR drops the reference component, so the surviving names must be read off the result; both that path and the CLR fallback keep them in column 0
            alr = get_additive_logratio_transformation(raw.reset_index(), raw.columns.tolist(), [], paired = False,
                                                       gamma = 0)
            raw = alr.select_dtypes(include = 'number').set_axis(alr.iloc[:, 0].values)
        df = raw.reset_index()
    X = np.array(df.iloc[:, 1:len(groups) + 1].T) if isinstance(groups, list) and groups else np.array(df.iloc[:, 1:].T)
    spread = X.std(axis = 0)
    X_pca, shares = _pca((X - X.mean(axis = 0)) / np.where(spread > 1e-12 * np.maximum(np.abs(X).max(axis = 0), 1), spread, 1))
    percent_var = np.round(shares * 100)
    percent_var_labels = [f'PC{x}' for x in range(1, len(percent_var) + 1)]
    df_pca = pd.DataFrame(X_pca)
    # The samples X holds, by name, which each point carries; outside df_pca, whose merge below joins on every column it shares with the metadata
    names = [str(c) for c in (df.columns[1:len(groups) + 1] if isinstance(groups, list) and groups else df.columns[1:])]
    # merge with metadata
    if isinstance(groups, pd.DataFrame):
        df_pca['id'] = groups.id.values.tolist()
        df_pca = df_pca.merge(groups)
    # manual grouping assignment
    if isinstance(groups, list):
        color = groups
    # make plot
    fig, axes = subplots(1, 2, figsize = (11, 4.8)) if eigenvalues else subplots()
    ax = axes[0] if eigenvalues else axes
    # A metadata column by name, or one label per sample
    hue, style, sizes = (df_pca[v].values if isinstance(v, str) else v or None for v in (color, shape, size))
    ax.scatter(df_pca[pc_x - 1], df_pca[pc_y - 1], hue = hue, style = style, size = sizes, hue_label = color if isinstance(color, str) else 'Group',
               style_label = shape, size_label = size, names = names)
    ax.set(xlabel = f'PC{pc_x}: {percent_var[pc_x - 1]}% variance',
           ylabel = f'PC{pc_y}: {percent_var[pc_y - 1]}% variance')
    if title is not None:
        ax.set_title(title)
    if eigenvalues:
        axes[1].bar(percent_var_labels, percent_var, color = 'a1')
        axes[1].set(ylabel = 'Explained Variance (%)', xlabel = 'Principal Component')
        axes[1].set_xticks(range(len(percent_var)), percent_var_labels, rotation = 45)
    finish(fig, filepath = filepath, interactive = interactive)


def get_pcoa(
        df: pd.DataFrame | str | Path,  # Abundance dataframe or filepath (glycans as rows, samples as columns) or a square distance matrix, e.g., from get_distance_matrix or get_biodiversity
        groups: list[str | int] | None = None,  # Group label per sample for coloring and PERMANOVA; default: from the frame's contrasts
        dist_func: str | Callable[[list, list], float] = 'euclidean',  # scipy.spatial.distance metric name or callable on two lists; euclidean on CLR data is the Aitchison distance
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known', 'exhaustive'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str = 'CLR',  # Transform data before computing distances: 'CLR', 'ALR', or '' for none
        pco_x: int = 1,  # Principal coordinate for x-axis
        pco_y: int = 2,  # Principal coordinate for y-axis
        permutations: int = 999,  # Number of permutations for PERMANOVA
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        filepath: str | Path = '',  # Path to save plot
        title: str | None = None,  # Plot title; None for none
        interactive: bool = False  # An SVG file, and the plot inline in a notebook, answer the mouse: each sample's name, group, and place, and the same sample in every other interactive figure
) -> pd.DataFrame:  # Sample coordinates on all principal coordinates, explained variance and PERMANOVA in .attrs
    "Performs principal coordinate analysis (PCoA) on any sample distance matrix with group-based visualization and PERMANOVA"
    random_state = 0 if random_state is None else random_state
    if isinstance(df, (str, Path)):
        df = read_abundances(df)
    if df.shape[0] == df.shape[1] and df.index.equals(df.columns):
        dm = df
    else:
        df = _glycans_to_column(df)
        if groups is None and isinstance(df, GlycoDataFrame) and df._contrasts:
            groups = list(df.groups)
            df = df[[df._glycan_col or df.columns[0]] + [c for c in df.columns if c in df._contrasts]]  # the labels only cover the contrast columns, one per row of the distance matrix
        dm = get_distance_matrix(df, dist_func = dist_func, motifs = motifs, feature_set = feature_set,
                                 custom_motifs = custom_motifs, transform = transform)
    n = len(dm)
    if groups is not None and len(groups) != n:
        raise ValueError(
            f"get_pcoa got {len(groups)} group labels for {n} samples; exactly one label per sample is required.")
    # Classic multidimensional scaling: eigendecomposition of the Gower-centered squared distances
    J = np.eye(n) - np.ones((n, n)) / n
    vals, vecs = np.linalg.eigh(-0.5 * J @ np.square(dm.to_numpy(dtype = float)) @ J)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    keep = vals > 1e-10 * max(vals[0],
                              1e-12)  # non-euclidean metrics such as braycurtis yield negative eigenvalues, which have no real coordinates
    if keep.sum() < max(pco_x, pco_y):
        raise ValueError(
            f"Only {keep.sum()} principal coordinates carry variance, so pco_x = {pco_x} and pco_y = {pco_y} cannot both be plotted.")
    coords = pd.DataFrame(vecs[:, keep] * np.sqrt(vals[keep]), index = dm.index,
                          columns = [f'PCo{i + 1}' for i in range(keep.sum())])
    coords.attrs['explained_variance'] = vals[keep] / vals[keep].sum()
    fig, ax = subplots()
    ax.scatter(coords.iloc[:, pco_x - 1].values, coords.iloc[:, pco_y - 1].values,
               hue = [str(g) for g in groups] if groups is not None else None, names = [str(s) for s in coords.index])
    ax.set(xlabel = f'PCo{pco_x}: {coords.attrs["explained_variance"][pco_x - 1] * 100:.1f}% variance',
           ylabel = f'PCo{pco_y}: {coords.attrs["explained_variance"][pco_y - 1] * 100:.1f}% variance')
    if groups is not None:
        counts = Counter(groups)
        if len(counts) > 1 and all(c > 1 for c in counts.values()):
            coords.attrs['permanova'] = permanova_with_permutation(dm, group_labels = groups,
                                                                   permutations = permutations,
                                                                   random_state = random_state)
            ax.text(0.02, 0.98,
                    f'PERMANOVA F = {coords.attrs["permanova"][0]:.2f}, p = {coords.attrs["permanova"][1]:.3g}',
                    axes_fraction = True, va = 'top')
            # A band of its own above the points
            y_lo, y_hi = coords.iloc[:, pco_y - 1].min(), coords.iloc[:, pco_y - 1].max()
            ax.set_ylim(y_lo - 0.05 * (y_hi - y_lo), y_hi + 0.15 * (y_hi - y_lo))
    if title is not None:
        ax.set_title(title)
    finish(fig, filepath = filepath, interactive = interactive)
    return coords


def _root_families(dag: nx.DiGraph # motif containment DAG
                   ) -> dict[str, str]: # motif to its family, the rarest root it descends from (a root is its own family)
    "Assigns each motif of a containment DAG to its rarest root ancestor, so that branches with different null proportions each get their own pi0 estimate instead of sharing a global one"
    desc = {r: nx.descendants(dag, r) for r in dag if not dag.in_degree(r)}
    # a node's root ancestors are exactly the roots whose descendant set already contains it, so no per-node ancestor walk is needed
    anc_roots = {}
    for r, d in desc.items():
        for g in d:
            anc_roots.setdefault(g, []).append(r)
    return {g: min(anc_roots.get(g, []) + ([g] if g in desc else []), key = lambda a: (len(desc[a]), a)) for g in dag}


def select_grouping(
        cohort_b: pd.DataFrame,  # Case samples dataframe
        cohort_a: pd.DataFrame,  # Control samples dataframe
        glycans: list[str],  # List of glycans in IUPAC-condensed nomenclature
        p_values: list[float],  # Associated p-values from statistical tests
        paired: bool = False,  # Whether samples are paired
        grouped_BH: bool = False,  # Use two-stage adaptive Benjamini-Hochberg
        dag: nx.DiGraph | None = None  # Motif containment DAG; groups motifs by rarest ancestral family instead of by glycan class
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:  # (group:glycans dict, group:p-values dict)
    "Evaluates optimal glycan grouping strategies (by core type, Sia/Fuc content, or N-glycan type) based on intraclass correlation coefficient, enabling group-aware multiple testing correction"
    if not grouped_BH:
        return {"group1": glycans}, {"group1": p_values}
    if dag is not None:
        family = _root_families(dag)

        def group_by_family(gs, ps):
            gg, gp = {}, {}
            for g, p in zip(gs, ps):
                grp = family.get(g, "rest")
                gg.setdefault(grp, []).append(g)
                gp.setdefault(grp, []).append(p)
            for k in [k for k, v in gg.items() if len(v) < 2 and k != "rest"]:
                gg.setdefault("rest", []).extend(gg.pop(k))
                gp.setdefault("rest", []).extend(gp.pop(k))
            return gg, gp

        grouped_glycans, grouped_p_values = group_by_family(glycans, p_values)
        if all(len(g) > 1 for g in grouped_glycans.values()):
            print("Chosen grouping: by_motif_family")
            return grouped_glycans, grouped_p_values
        return {"group1": glycans}, {"group1": p_values}
    funcs = {"by_Sia/Fuc": group_glycans_sia_fuc}
    if any([g.endswith("GalNAc") for g in glycans]):
        funcs["by_core"] = group_glycans_core
    elif any([g.endswith("GlcNAc(b1-4)GlcNAc") for g in glycans]):
        funcs["by_Ntype"] = group_glycans_N_glycan_type
    out = {}
    for desc, func in funcs.items():
        grouped_glycans, grouped_p_values = func(glycans, p_values)
        if any([len(g) < 2 for g in grouped_glycans.values()]):
            continue
        intra, inter = compare_inter_vs_intra_group(cohort_b, cohort_a, glycans, grouped_glycans, paired = paired)
        out[desc] = ((intra, inter), (grouped_glycans, grouped_p_values))
    if not out:
        return {"group1": glycans}, {"group1": p_values}
    desc = list(out.keys())[np.argmax([v[0][0] - v[0][1] for k, v in out.items()])]
    intra, inter = out[desc][0]
    grouped_glycans, grouped_p_values = out[desc][1]
    if intra > inter:
        print("Chosen grouping: " + desc)
        print("ICC of grouping: " + str(intra))
        print("Inter-group correlation of grouping: " + str(inter))
        return grouped_glycans, grouped_p_values
    return {"group1": glycans}, {"group1": p_values}


def _group_design(samples: list, # sample names, in column order
                  groups: list | None, # group label of each sample; None with time
                  spec: Any, # what to test: a term ('group', 'group:factor', 'time') or a contrast of the groups, as _hypothesis takes it
                  factor: list | None = None, # label of a second factor crossed with the groups, per sample
                  subjects: list | None = None, # the pair of each sample, for paired samples
                  covariates: pd.DataFrame | pd.Series | dict | None = None, # per-sample nuisance variables indexed by sample name (a dict maps samples to one covariate)
                  time: list | None = None, # instead of groups, a numeric value per sample (get_time_series' timepoints) whose slope is tested
                  random: bool = False, # whether the pairs get a random intercept, as (1 | subject) in a formula, instead of one mean each
                  replicates: list | None = None # the biological sample each column measured, for technical replicates, which gets a random intercept, as (1 | sample) in a formula
                  ) -> tuple[dict, tuple, dict]: # (design, hypothesis, layout)
    "The linear model of a call by groups or by timepoints, which then runs through the same engine as a formula: groups, factor, pairs, and timepoints become the variables group, factor, subject, and time, a numeric covariate with more than two values a slope, any other covariate a factor, and a constant one nothing"
    meta = pd.DataFrame(index = list(samples))
    if meta.index.duplicated().any():
        raise ValueError(f"Samples {meta.index[meta.index.duplicated()].unique().tolist()[:5]} appear more than once in the comparison; give every sample a column name of its own and one group.")
    for name, lab in (('subject', subjects), ('group', groups), ('factor', factor)):
        if lab is not None:
            lab = np.asarray(lab).tolist()  # one type for all labels, so 1 and 1.0 are one group
            order = list(dict.fromkeys(lab)) if name == 'subject' else np.unique(lab).tolist()
            meta[name] = pd.Categorical([str(x) for x in lab], categories = [str(x) for x in order])
    if time is not None:
        meta['time'] = np.asarray(time, dtype = float)
    if replicates is not None:
        meta['sample'] = replicates
    terms = (['(1 | subject)' if random else 'subject'] if subjects is not None else []) + (['(1 | sample)'] if replicates is not None else []) + (['time'] if time is not None else ['group * factor' if factor is not None else 'group'])
    if covariates is not None:
        cov = covariates.copy() if isinstance(covariates, pd.DataFrame) else pd.Series(covariates).to_frame()
        if cov.index.duplicated().any():
            raise ValueError(f"covariates lists samples more than once ({cov.index[cov.index.duplicated()].unique().tolist()[:5]}); give one value per sample.")
        missing = [s for s in samples if s not in cov.index]
        if missing:
            raise ValueError(f"covariates has no value for samples {missing[:5]}{' ...' if len(missing) > 5 else ''}; index it by sample name, with a value for every sample tested.")
        cov = cov.loc[list(samples)]
        if cov.isna().any().any():
            raise ValueError(f"covariates has missing values for {cov.index[cov.isna().any(axis = 1)].tolist()[:5]}; every tested sample needs a value.")
        for i, c in enumerate(cov.columns):
            v = cov[c]
            if v.nunique() > 1:  # a constant covariate explains nothing
                meta[f'covariate{i}'] = v.to_numpy(dtype = float) if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) and v.nunique() > 2 else pd.Categorical(v.astype(str).to_numpy())
                terms.append(f'covariate{i}')
    confounded = "The covariates explain the timepoints completely, or a covariate repeats another covariate, so no trend can be told apart from them." if time is not None else \
        "The covariates are confounded with the groups or with each other (a covariate is constant within each group, repeats the grouping, or repeats another covariate), so their effects cannot be told apart."
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # the pairs of the second pair of groups absorb the factor, as they should
        try:
            design = _design_matrix(meta, '~ ' + ' + '.join(terms))
        except ValueError as e:
            raise ValueError(confounded if 'confounded' in str(e) else str(e)) from None
    if len(design['names']) - len(design['kept']) > (subjects is not None and factor is not None):
        raise ValueError(confounded)
    hypothesis = _hypothesis(design, spec)
    return design, hypothesis, _layout(design, hypothesis)


def _formula_setup(df: pd.DataFrame, # abundance table, glycans in the first column
                   metadata: pd.DataFrame | None, # per-sample variables indexed by sample name; default: the frame's metadata
                   formula: str, # R-style formula over metadata's columns
                   spec: Any, # what to test, as _hypothesis takes it; None for the default
                   t: bool # one comparison (get_differential_expression), else a term or several comparisons (get_glycanova)
                   ) -> tuple[dict, tuple, dict, Any, list, list, list, bool]: # (design, hypothesis, layout, spec, samples, group1, group2, paired): with two cells, group1 holds the reference and group2 the other, paired by the pairing factor where it pairs them all; otherwise group1 is the cell of every sample and group2 is empty
    "Reads a formula and what it tests: every sample of the table that metadata describes is fit, and preprocessing works within the cells of the hypothesis. A factor with at most two samples per level pairs samples, so the default is the first other term (for one comparison, a factor of two levels, its second level against its first)"
    if metadata is None and isinstance(df, GlycoDataFrame):
        metadata = df.metadata
    gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
    samples = [c for c in df.columns if c != gcol and metadata is not None and c in metadata.index]
    if not samples:
        raise ValueError("formula needs metadata: per-sample variables indexed by the sample column names (a GlycoDataFrame brings its own), and none of the samples has any.")
    design = _design_matrix(metadata, formula, samples = samples)
    main = [tm for tm in design['terms'] if not (len(tm) == 1 and tm[0] in design['levels'] and design['data'][tm[0]].astype(str).value_counts().max() <= 2)] or design['terms']  # a pairing factor is only one beside other terms: '~ group' with duplicates tests its groups
    if spec is None and t:
        v = main[0][0] if len(main[0]) == 1 and main[0][0] in design['levels'] and len(design['levels'][main[0][0]]) == 2 else None
        if v is None:
            raise ValueError(f"Name the comparison of '{formula}' with contrast, as (variable, level, reference level) or an expression over cells; the default is only for a first term that is a factor of two levels.")
        spec = (v, design['levels'][v][1], design['levels'][v][0])
    elif spec is None:
        spec = ':'.join(main[0])
    hypothesis = _hypothesis(design, spec)
    if t and len(np.atleast_2d(hypothesis[1])) > 1:
        raise ValueError(f"{hypothesis[2]} has {len(np.atleast_2d(hypothesis[1]))} degrees of freedom, and this analysis tests one comparison; give a contrast of two levels or cells, or test the term with get_glycanova(formula = ..., test = ...).")
    layout = _layout(design, hypothesis)
    code, C = layout['code'], layout['C']
    if len(layout['cells']) != 2:
        return design, hypothesis, layout, spec, samples, code.tolist(), [], False
    lo = int(np.argmin(C[0])) if C is not None else 0
    group1, group2, paired = [s for s, c in zip(samples, code) if c == lo], [s for s, c in zip(samples, code) if c != lo], False
    pairing = layout['block'] or design['random']
    if pairing is not None:
        subj = design['data'][pairing].astype(str)
        partner = dict(zip(subj.loc[group2], group2))
        if len(partner) == len(group2) and sorted(subj.loc[group1]) == sorted(partner):
            group2, paired = [partner[s] for s in subj.loc[group1]], True
    return design, hypothesis, layout, spec, samples, group1, group2, paired


def _cells_alone(design: dict, # from _design_matrix
                 hypothesis: tuple, # from _hypothesis
                 layout: dict, # from _layout
                 paired: bool # whether every sample of the two cells has its partner in the other, from _formula_setup
                 ) -> bool: # whether the formula is a comparison of two groups, of pairs, or of all groups of one factor
    "Whether a formula says no more than groups do, so that the tests of groups apply: its terms form the cells and nothing beside them, except for complete pairs"
    if design['random'] is not None:
        return False
    beside = [t for t in design['terms'] if not set(t) <= set(layout['variables'])]
    if len(layout['cells']) == 2:
        return paired and beside == [(layout['block'],)] or not beside
    return not beside and len(design['terms']) == 1 and layout['term'] == design['terms'][0] and len(layout['variables']) == 1


def _per_subject(design: dict, # from _design_matrix
                 code: np.ndarray, # cell of each sample
                 *tables: np.ndarray # values, features x samples, NaN where unmeasured
                 ) -> tuple: # (first sample, subject, and cell per unit, then every table as features x units)
    "One value per subject and cell, the mean of its measured samples, so that repeated samples count once in the tests that take independent ones; without a random effect, the samples as they are"
    if design['random'] is None:
        return np.arange(len(code)), np.arange(len(code)), code, *tables
    units, first, which = np.unique(np.column_stack([design['blocks'], code]), axis = 0, return_index = True, return_inverse = True)
    U = (which.reshape(-1, 1) == np.arange(len(units))).astype(float)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        return first, units[:, 0], units[:, 1], *[np.nan_to_num(t) @ U / (np.isfinite(t) @ U) for t in tables]


def _model_tests(Y: np.ndarray, # transformed values, features x the design's samples, NaN where unmeasured
                 design: dict, # from _design_matrix
                 hypothesis: tuple, # from _hypothesis
                 layout: dict, # from _layout
                 spec: Any = None, # what _hypothesis read the hypothesis from, to read it again from the design of the cells alone; None fits no feature by that design
                 neighbors: list | None = None, # containment neighbors per feature, as from dag_neighbors
                 moderate: bool = False, # whether to moderate the residual variances
                 scale_var: float = 0.0, # scale uncertainty of a log-ratio, added to the residual variance
                 treat: float | None = None, # TREAT, as for _moderated_test
                 t: bool = True # the t test of one row, else the F test
                 ) -> dict: # _linear_fit's output, with 'p', 'stat', 's2' (unmoderated residual variance) and 'adjusted' (Y without the centered part of the terms outside the cells)
    "Tests a hypothesis of the linear model for every feature. A feature whose measured samples cannot fit the whole model (a covariate level they leave empty) is fit by the model of the cells alone, which is the plain comparison of its groups"
    fit = _linear_fit(Y, design, hypothesis = hypothesis)
    redo = ~(fit['full'] & np.isfinite(fit['ssh'])) & (layout['reduced'] is not None and spec is not None)
    if redo.any():
        for k, v in _linear_fit(Y[redo], {**layout['reduced'], 'pool': fit.get('pool')}, hypothesis = _hypothesis(layout['reduced'], spec)).items():
            if isinstance(v, np.ndarray):
                fit[k][redo] = v
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        s2 = fit['ssr'] / fit['dfr']
        p, stat, _ = _moderated_test(s2, fit['dfr'], est = fit['est'][:, 0], var = fit['var'], neighbors = neighbors, moderate = moderate, scale_var = scale_var, treat = treat) if t else \
            _moderated_test(s2, fit['dfr'], ssh = fit['ssh'], q = fit['q'], neighbors = neighbors, moderate = moderate, scale_var = scale_var, treat = treat)
    zc = [c for tm in design['terms'] if not set(tm) <= set(layout['variables']) and tm != (layout['block'],) for c in design['term_columns'][tm]]
    adj = np.array(Y, dtype = float)
    if zc:  # each feature's fit of the whole model, over the samples it was measured in, without its part outside the cells (centered, so each feature keeps its level)
        Z, ok = design['X'][:, zc] - design['X'][:, zc].mean(axis = 0), np.isfinite(adj)
        for mask in np.unique(ok, axis = 0):
            rows = (ok == mask).all(axis = 1) & ~redo
            if rows.any() and mask.any():
                b = np.linalg.lstsq(design['X'][mask], adj[np.ix_(rows, mask)].T, rcond = None)[0]
                adj[np.ix_(rows, mask)] -= (Z[mask] @ b[zc]).T
    return {**fit, 'p': p, 'stat': stat, 's2': s2, 'adjusted': adj}


def _absent_tests(values: np.ndarray, # transformed values of the features absent from a whole cell, features x the design's samples
                  detected: np.ndarray, # their detection, same layout
                  censor: np.ndarray | None, # the bound below which each undetected value lies, same layout (from preprocess_data with experiment = "anova")
                  design: dict, # from _design_matrix
                  layout: dict, # from _layout
                  random_state: int | np.random.Generator | None = None # random state of the detection test
                  ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int] | None: # (p-value, F statistic (None for a detection test), effect, hypothesis df), or None for a hypothesis that is not about cells: Cohen's h of the detection rates for two cells, else Cramer's V, the difference in differences of Cohen's h for an interaction of two factors, and a contrast of Cohen's h for one comparison
    "Tests the features absent from a whole cell, whose floor has no spread or log-ratio to compare: by their detection where the hypothesis compares two cells or the levels of one variable, else by the censored likelihood of their log-ratios, guarded against detection that differs by chance. With a random effect, a subject counts once per cell, detected if any of its samples there is, and once per level where the comparison averages over a variable it varies in"
    if layout['C'] is None:
        return None
    data = design['data']
    if design['random'] is not None:
        over = [i for i, v in enumerate(layout['variables']) if v not in layout['tested'] and data[v].astype(str).groupby(design['blocks']).nunique().max() > 1]
        if over:  # these cells differ only in what a subject was measured at repeatedly, and the comparison averages over it
            short = [tuple(x for i, x in enumerate(c) if i not in over) for c in layout['cells']]
            cells = list(dict.fromkeys(short))
            merged = np.array([cells.index(c) for c in short])
            C = np.column_stack([layout['C'][:, merged == j].sum(axis = 1) for j in range(len(cells))])
            layout = {**layout, 'variables': [v for i, v in enumerate(layout['variables']) if i not in over], 'cells': cells, 'code': merged[layout['code']], 'C': C, 'involved': np.abs(C).max(axis = 0) > 1e-9}
        first, who, code, values, detected, *rest = _per_subject(design, layout['code'], np.where(detected, values, np.nan), np.asarray(detected, dtype = float), *([] if censor is None else [censor]))
        data, values, detected, censor, layout = data.iloc[first], np.nan_to_num(values), detected > 0, rest[0] if rest else None, {**layout, 'code': code}
    code, inv, C, term = layout['code'], np.flatnonzero(layout['involved']), layout['C'], layout['term']
    if len(inv) == 2 or len(layout['variables']) == 1:
        if len(inv) == 2 and C[0, inv[0]] > C[0, inv[1]]:
            inv = inv[::-1]  # the reference first, so that the effect runs the way of the contrast
        members, paired = [np.flatnonzero(code == c) for c in inv], False
        if design['random'] is not None:
            paired = len(inv) == 2 and np.array_equal(who[members[0]], who[members[1]])  # every subject in both cells
        elif len(inv) == 2 and layout['block'] is not None:
            subj = design['data'][layout['block']].astype(str).to_numpy()
            where = {s: i for i, s in zip(members[1], subj[members[1]])}
            if len(where) == len(members[1]) == len(members[0]) and all(s in where for s in subj[members[0]]):
                members[1], paired = np.array([where[s] for s in subj[members[0]]]), True
        p, eff = detection_test(detected, [m.tolist() for m in members], paired = paired, random_state = random_state)
        return p, None, eff, len(inv) - 1
    use, levels = np.isin(code, inv), design['levels']
    if term is not None and len(term) == 2 and set(term) == set(layout['variables']):
        a, b = [np.array([levels[v].index(x) for x in data[v].astype(str)])[use] for v in term]
        p, F, h = censored_interaction_test(values[:, use], detected[:, use], censor[:, use], a, b)
        return p, F, h, len(C)
    sub, strata = np.searchsorted(inv, code[use]), []
    for v in layout['tested']:  # detection has to differ across the levels of each tested variable within the levels of the others
        i, by = layout['variables'].index(v), {}
        for j, c in enumerate(inv):
            by.setdefault(layout['cells'][c][:i] + layout['cells'][c][i + 1:], []).append(j)
        strata.append([[np.flatnonzero(sub == j) for j in js] for js in by.values() if len(js) > 1])
    p, F, h = censored_contrast_test(values[:, use], detected[:, use], censor[:, use], sub, C[:, inv], strata)
    return p, F, h, int(np.linalg.matrix_rank(C))


def _model_decomposition(full: pd.DataFrame, # untransformed shares of the features, features x samples (preprocess_data's df_org)
                         transformed: pd.DataFrame, # transformed values of the tested features, features x samples
                         design: dict, # from _design_matrix
                         hypothesis: tuple, # from _hypothesis
                         layout: dict, # from _layout
                         spec: Any, # what _hypothesis read the hypothesis from
                         dag: nx.DiGraph, # containment DAG
                         motif_parts: dict, # parent to its atoms, from preprocess_data
                         scale_var: float, # scale uncertainty of a log-ratio
                         alpha: float, # significance threshold of the corrections
                         order: list[str], # features in the row order of the results table
                         top: int | None = 5, # how many contexts 'Explained by' names
                         t: bool = True, # the t test of one comparison with signed share shifts (get_differential_expression), else the F test with unsigned ones (get_glycanova)
                         random_state: int | np.random.Generator | None = 0 # random state of the permutation tests
                         ) -> dict[str, list]: # the decomposition columns, from _decomposition_columns
    "Decomposes every parent of the containment DAG into its contexts and tests them with the hypothesis of the marginal values: all parts at once by the multivariate linear model (for two cells alone, Hotelling's T2, paired or not, or a permutation test where the samples are too few), each context against the rest of the parent, and the residual part that no child covers"
    samples, cells, code, C, term, variables = design['samples'], layout['cells'], layout['code'], layout['C'], layout['term'], layout['variables']
    inv, members = np.flatnonzero(layout['involved']), [np.flatnonzero(layout['code'] == c) for c in range(len(cells))]
    idx = [full.columns.get_loc(s) for s in samples]
    ref = np.nanmedian(np.log2(full.loc[transformed.index].values[:, idx] + 0.0000001) - transformed[samples].values, axis = 0)
    two, paired = t and len(cells) == 2 and layout['reduced'] is None and C is not None and design['random'] is None, False
    who = np.arange(len(samples)) if design['random'] is None else design['blocks']
    if two:  # two cells alone, as a two-group comparison: the reference cell first, and with a pairing factor, the pairs in its order
        a, b = (members[inv[0]], members[inv[1]]) if C[0, inv[0]] < C[0, inv[1]] else (members[inv[1]], members[inv[0]])
        if layout['block'] is not None:
            subj = design['data'][layout['block']].astype(str).to_numpy()
            where = {s: i for i, s in zip(b, subj[b])}
            kept = [i for i in a if subj[i] in where]
            a, b, paired = np.array(kept, dtype = int), np.array([where[subj[i]] for i in kept], dtype = int), True

    def contexts(L):  # the contexts' terms through the model of the marginal values, untested where fewer than two cells hold two measurements
        f, meas = _model_tests(L, design, hypothesis, layout, spec = spec, t = t), np.isfinite(L)
        keep = np.isfinite(f['ssh']) & (f['dfr'] > 0) & ((np.column_stack([meas[:, members[c]].sum(axis = 1) for c in inv]) >= 2).sum(axis = 1) >= 2)
        return [np.where(keep, x, np.nan) for x in (f['ssh'] / f['q'], f['ssr'], f['dfr'], f['q'])]

    rows = {}
    pos, F = {m: i for i, m in enumerate(full.index)}, full.values
    for p in [m for m in full.index if m in dag and dag.out_degree(m)]:
        kids = [c for c in dag.successors(p) if c in pos]
        others, resid, names = _parent_parts(F[pos[p]], F[[pos[c] for c in kids]], motif_parts.get(p), kids)
        others, resid = others[:, idx], resid[idx]
        # A sample without an own context has no residual part at all, and a clipped zero is a fabricated -23 in log space rather than a measurement
        usable = resid > 1e-6
        # A per-sample scalar cancels from a logratio of parts, so these balances carry no reference frame and no scale model; alone among the outputs they are pure data
        parts = np.vstack([others, np.where(usable, resid, np.nan)])
        parts = parts[(parts > 1e-6).any(axis = 1)]  # a part that never occurs is not in the sub-composition and cannot redistribute
        with np.errstate(invalid = 'ignore', divide = 'ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            shares = np.vstack([others, resid]) / (others.sum(axis = 0) + resid)
            S = np.vstack([np.nanmean(shares[:, m], axis = 1) for m in members])
            if t and C is not None and len(C) == 1:  # the comparison applied to the cells' mean shares
                shift = C[0, inv] @ S[inv]
            elif term is not None and set(term) <= set(variables) and len(term) <= 2:  # the spread of a factor's level means, or the largest difference in differences of two, over the other cell variables
                lv = [[x for x in design['levels'][v] if any(cells[c][variables.index(v)] == x for c in inv)] for v in term]
                means = {key: np.nanmean([S[c] for c in inv if tuple(cells[c][variables.index(v)] for v in term) == key], axis = 0) for key in iter_product(*lv)}
                shift = (np.nanmax([means[(x,)] for x in lv[0]], axis = 0) - np.nanmin([means[(x,)] for x in lv[0]], axis = 0)) if len(term) == 1 else \
                    np.nanmax(np.abs([means[a2, b2] - means[a1, b2] - means[a2, b1] + means[a1, b1] for a1, a2 in combinations(lv[0], 2) for b1, b2 in combinations(lv[1], 2)]), axis = 0)
            else:  # a hypothesis beyond cells: its estimates on the shares
                shift = np.nanmax(np.abs(_linear_fit(shares, design, hypothesis = hypothesis)['est']), axis = 1)
            shift = (shift * 100)[:len(names) + int(usable.any())]  # a parent without an own context in any sample has no own share to move
            stats = (np.nanmean(np.where(usable, resid, 0.0) / (others.sum(axis = 0) + resid)), np.nanmax(np.abs(shift)))
        # A balance is only defined in a sample where every part was measured; a structurally missing cell is not a zero, and leaving it in makes the whole row's std NaN, fails the variance filter, and empties bal
        obs = ~np.isnan(parts).any(axis = 0)
        if two:
            sel = obs[a] & obs[b] if paired else None
            cols_b = np.column_stack([a[sel], b[sel]]).ravel() if paired else np.concatenate([a[obs[a]], b[obs[b]]])
            b1, b2 = np.flatnonzero(np.isin(cols_b, a)), np.flatnonzero(~np.isin(cols_b, a))
        else:
            cols_b = np.flatnonzero(obs)
        # The parts sum to the parent, so they are a genuine sub-composition; subtracting one part gives its additive logratio, which is the isometric test in disguise (Hotelling's T2 is affine-invariant) and drops the evenness direction that dividing by the parent leaves behind
        bal = np.log2(parts[:, cols_b] + 0.0000001)
        bal = bal[1:] - bal[0] if len(bal) > 1 else bal[:0]
        bal = bal[bal.std(axis = 1, ddof = 1) > 1e-9] if len(bal) and len(cols_b) > 1 else bal[:0]
        if two:
            bal_p = hotellings_t2(bal[:, b1].T, bal[:, b2].T, paired = paired)[1] if 0 < len(bal) < min(len(b1), len(b2)) else np.nan
            # More parts than samples leave T2 undefined; a permutation test on the Aitchison distances, which needs no covariance, still answers, and so do the contexts, which _decomposition_columns joins with either
            if np.isnan(bal_p) and len(bal) and min(len(b1), len(b2)) > 1:
                lr = np.log2(parts[:, cols_b] + 0.0000001)
                lr = lr - lr.mean(axis = 0)
                if paired:
                    diffs = lr[:, b2] - lr[:, b1]
                    flips = np.vstack([np.ones(diffs.shape[1]), np.random.default_rng(random_state).choice([-1.0, 1.0], (999, diffs.shape[1]))])
                    norms = ((flips @ diffs.T) ** 2).sum(axis = 1)
                    bal_p = (np.sum(norms[1:] >= norms[0]) + 1) / len(flips)
                else:
                    from scipy.spatial.distance import pdist, squareform
                    bal_p = permanova_with_permutation(squareform(pdist(lr.T, metric = 'euclidean')), group_labels = [0 if k in b1 else 1 for k in range(len(cols_b))], permutations = 999, random_state = random_state)[1]
        else:  # the hypothesis of the multivariate linear model; a refusal comes from the few samples that measured every part, which then leave the redistribution untested
            try:
                bal_p = manova_design(bal, design['X'][obs], hypothesis, min(len(set(who[members[c][obs[members[c]]]])) for c in inv if obs[members[c]].any()), blocks = None if design['random'] is None else who[obs], ratio = (design.get('pool') or (0.0,))[0])[1] if len(bal) and obs[np.isin(code, inv)].any() else np.nan
            except (ValueError, np.linalg.LinAlgError):
                bal_p = np.nan
        stats = (*stats, context_terms(parts, model = contexts))
        explained = _explained_by((names + ['own'])[:len(shift)], shift, top = top, signed = t)
        enough = ((usable[a] & usable[b]).sum() >= 2 if paired else min(usable[a].sum(), usable[b].sum()) >= 2) if two else all(usable[members[c]].sum() >= 2 for c in inv)
        if not enough:
            rows[p] = (explained, np.nan, np.nan, bal_p, *stats)  # a parent that occurs only inside its children is purely inherited (Own share 0), and one whose own context is too rare in a cell is untested: neither has a residual test
            continue
        r = np.log2(np.maximum(resid, 0.0000001)) - ref
        if two:
            ok = usable[a] & usable[b] if paired else None
            r_a, r_b = (r[a][ok], r[b][ok]) if paired else (r[a][usable[a]], r[b][usable[b]])
            rows[p] = (explained, _ttest_pvalue(r_b, r_a, paired = paired, scale_var = scale_var), cohen_d(r_b, r_a, paired = paired)[0], bal_p, *stats)  # r is NaN-free here, so this is the nan_policy = 'omit' test
            continue
        f = _model_tests(np.where(usable, r, np.nan)[None], design, hypothesis, layout, spec = spec, scale_var = scale_var, t = t)  # the residual part through the model of the marginal values
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            eff = f['est'][0, 0] / max(f['sd'][0], 1e-6) if t else (f['ssh'][0] - f['q'][0] * f['s2'][0]) / (f['ssh'][0] + (f['n'][0] - f['q'][0]) * f['s2'][0])
        rows[p] = (explained, f['p'][0], eff, bal_p, *stats)
    return _decomposition_columns(rows, order, alpha)


@_abundance_input('df')
def get_differential_expression(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1) and abundance values in subsequent columns
        group1: list[str | int] | None = None,  # Column indices/names for first group; default: from the frame's contrasts
        group2: list[str | int] | None = None,  # Column indices/names for second group; default: from the frame's contrasts
        motifs: bool = False,  # Analyze motifs instead of sequences; per glycosite (protein_site_motif) for glycoproteomics data
        feature_set: str | list[str] = ['exhaustive', 'known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        paired: bool | None = None,  # Whether samples are paired; each pair then has a random intercept, as with formula = '~ group + (1 | subject)'; default: from the frame
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        sets: bool = False,  # Identify clusters of correlated glycans
        set_thresh: float = 0.9,  # Correlation threshold for clusters
        effect_size_variance: bool = False,  # Calculate effect size variance
        min_samples: float = 0.1,  # Min fraction (0-1) of non-zero samples required
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"; None auto-decides
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, added to the variance of the tests
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        moderate_variance: bool = True,  # Empirical-Bayes variance moderation, with the containment DAG as the prior neighborhood
        glycoproteomics: bool | None = None,  # Whether data is from glycoproteomics (rows protein_site_glycan); default: whenever every row label is protein_site_glycan
        min_change: float = 0.03,  # log2 change a motif's moderated (or covariate-adjusted) test is held against (TREAT, McCarthy and Smyth 2009) when the two largest groups have 6 samples or more; Welch's test (moderate_variance = False) takes none; 0 tests against no change
        level: str = 'peptide',  # Analysis level for glycoproteomics
        monte_carlo: bool = False,  # Use Monte Carlo for technical variation
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        top_explained: int | None = 5,  # How many contexts to name in 'Explained by', those whose share of the parent moved most; None names all of them
        covariates: pd.DataFrame | pd.Series | dict | None = None,  # per-sample nuisance variables indexed by sample name (e.g., secretor status, sex, age, batch; a dict maps samples to one covariate); each feature is fit as group plus covariates and the group effect is tested within them
        interaction: tuple[list[str | int], list[str | int]] | None = None,  # a second pair of groups, (group3, group4): tests whether the change from group1 to group2 differs from the change from group3 to group4 (their interaction, e.g., a drug's effect without and with a second drug, or a knockout's in two backgrounds), instead of the change itself; with paired, group3 and group4 are paired like group1 and group2
        formula: str | None = None,  # an R-style model of the samples' metadata, instead of group1, group2, paired, covariates, and interaction (e.g., '~ genotype * treatment + age', '~ timepoint + (1 | subject)' for paired samples, or '~ group * timepoint + (1 | subject)' for repeated samples of subjects that differ between groups): every sample that metadata describes is fit, and contrast is tested
        contrast: tuple | str | None = None,  # with formula, the one comparison tested: (variable, level, reference level), an expression over cells such as 'KO:drug - KO:ctrl - (WT:drug - WT:ctrl)', or a term of one degree of freedom such as 'genotype:treatment'; default: the first term's second level against its first, for a factor of two levels
        metadata: pd.DataFrame | None = None  # with formula, the per-sample variables, indexed by sample name; default: the frame's metadata
) -> GlycoDataFrame:  # DataFrame with log2FC (with interaction, the difference in differences, (group4 - group3) - (group2 - group1); with formula, the contrast's estimate), p-values, FDR-corrected p-values, and Cohen's d/Mahalanobis distance effect sizes (Cohen's h of the detection rates for features absent from a whole group); with motifs or glycoproteomics, every parent also gets its decomposition: 'Explained by' (its contexts, i.e., the children covering each part of it and 'own' for the part none covers, with their change in share of the parent in percentage points), 'Redistribution p-val' and 'Residual p-val' (FDR-corrected), 'Residual effect size', 'Own share' (the mean share of the parent that no child covers; 0 means purely inherited, with no residual test), and 'Share shift' (the largest change in share of any context, in percentage points)
    "Performs differential expression analysis using a moderated t-test (Welch's or the paired t-test with moderate_variance = False, Hotelling's T2 for sets, or a linear model with covariates, an interaction, or any formula of the samples' metadata) with multiple testing correction on glycomics abundance data"
    random_state = 0 if random_state is None else random_state
    if glycoproteomics and monte_carlo:
        raise ValueError(
            "monte_carlo is not available for glycoproteomics: the per-glycosite closure replaces the run-wide CLR that estimate_technical_variance simulates over, so no Monte Carlo frame is ever built.")
    if sets and monte_carlo:
        raise ValueError("sets are tested with Hotelling's T2 on the samples themselves, which monte_carlo would replace by its simulated instances; run sets without monte_carlo.")
    in_contrasts, in_name, in_prov = getattr(df, '_contrasts', {}), getattr(df, '_glyco_name', ''), getattr(df,
                                                                                                            '_provenance',
                                                                                                            {})
    group3, group4 = [], []
    if formula is not None:
        if group1 or group2 or paired or covariates is not None or interaction is not None:
            raise ValueError("formula describes the samples by their metadata, so it replaces group1, group2, paired, covariates, and interaction; leave those out.")
        if sets or monte_carlo:
            raise ValueError("formula fits one linear model of every sample, which sets (Hotelling's T2 of two groups) and monte_carlo (simulated instances of two groups) do not use; run those with group1 and group2.")
        design, hypothesis, layout, spec, quad, group1, group2, paired = _formula_setup(df, metadata, formula, contrast, True)
        two = len(layout['cells']) == 2
        gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
        df, df_org, group1, group2 = preprocess_data(df if two else df[[gcol] + quad], group1 = group1, group2 = group2, experiment = "diff" if two else "anova", motifs = motifs, glycoproteomics = glycoproteomics, impute = impute,
                                                     min_samples = min_samples, transform = transform, feature_set = feature_set, paired = paired, gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs,
                                                     random_state = random_state)
        # for grouping features, the samples of the cells the contrast takes with a positive sign against those it takes with a negative one
        control, case = (group1, group2) if two else ([s for s, c in zip(quad, layout['code']) if layout['C'] is not None and layout['C'][0, c] < 0], [s for s, c in zip(quad, layout['code']) if layout['C'] is not None and layout['C'][0, c] > 0])
        group1, group2 = control, case
    else:
        paired = df.paired if paired is None and isinstance(df, GlycoDataFrame) else bool(paired)
        if group1 is None and isinstance(df, GlycoDataFrame) and df._contrasts:
            group1, group2 = list(df.group1), list(df.group2)
        if group1 and not group2:  # an empty group2 crashed in the Levene step, and a group of one gave every feature a NaN p-value, which the final dropna turned into an empty result
            raise ValueError("get_differential_expression compares two groups, so group2 has to be given too; use get_glycanova for three or more groups.")
        if group1 and min(len(group1), len(group2)) < 2:
            raise ValueError(f"Each group needs at least two samples to estimate a variance; got {len(group1)} and {len(group2)}.")
        if covariates is not None and (paired or sets or monte_carlo):
            raise ValueError("covariates go into the two-group linear model, which paired samples (a per-sample covariate cancels within each pair), sets and monte_carlo do not use.")
        if interaction is not None:
            if sets or monte_carlo:
                raise ValueError("interaction tests one contrast of four group means, which sets (Hotelling's T2 of two groups) and monte_carlo (simulated instances of two groups) do not have.")
            if not group1 or len(interaction) != 2 or isinstance(interaction[0], (str, int)):
                raise ValueError("interaction takes a second pair of groups, (group3, group4), each a list of column names or indices, next to group1 and group2.")
            if custom_scale and not isinstance(custom_scale, dict):
                raise ValueError("A custom_scale of group2 over group1 has no meaning across four groups; give it as a dict, or leave it at 0.")
            cols = df.columns.tolist()
            missing = [c for g in (group1, group2, *interaction) for c in g if (c not in cols if isinstance(c, str) else not 0 < c < len(cols))]
            if missing:
                raise ValueError(f"Samples {missing} are not in the input; the groups take sample column names or column indices from 1 to {len(cols) - 1}.")
            group1, group2, group3, group4 = [[c if isinstance(c, str) else cols[c] for c in g] for g in (group1, group2, *interaction)]
            if min(len(group3), len(group4)) < 2:
                raise ValueError(f"Each group needs at least two samples to estimate a variance; got {len(group3)} and {len(group4)} in interaction.")
            if paired and (len(group1) != len(group2) or len(group3) != len(group4)):
                raise ValueError("For paired samples, group1 and group2 have to be the same size, and so do group3 and group4.")
            if len(set(group1 + group2 + group3 + group4)) < len(group1 + group2 + group3 + group4):
                raise ValueError("A sample is in more than one of the four groups; every sample belongs to one group.")
        if interaction is not None:  # the four groups are imputed and transformed as four groups, and only the tests pair them
            quad = group1 + group2 + group3 + group4
            gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
            df, df_org, _, _ = preprocess_data(df[[gcol] + quad], group1 = [1] * len(group1) + [2] * len(group2) + [3] * len(group3) + [4] * len(group4), group2 = [], experiment = "anova",
                                               motifs = motifs, glycoproteomics = glycoproteomics, impute = impute, min_samples = min_samples, transform = transform,
                                               feature_set = feature_set, gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs, random_state = random_state)
        else:
            df, df_org, group1, group2 = preprocess_data(df, group1 = group1, group2 = group2, experiment = "diff", motifs = motifs,
                                                         glycoproteomics = glycoproteomics, impute = impute,
                                                         min_samples = min_samples, transform = transform,
                                                         feature_set = feature_set,
                                                         paired = paired, gamma = gamma, custom_scale = custom_scale,
                                                         custom_motifs = custom_motifs,
                                                         monte_carlo = monte_carlo, random_state = random_state)
            quad = group1 + group2
        control, case = group1 + group3, group2 + group4
        if not sets and not monte_carlo:  # the groups as the linear model of a formula: group (and factor) as variables, pairs as subjects
            spec = 'group:factor' if interaction is not None else ('group', '2', '1')
            model = dict(samples = quad, groups = [1] * len(group1) + [2] * len(group2) + [1] * len(group3) + [2] * len(group4), spec = spec,
                         factor = [1] * len(group1 + group2) + [2] * len(group3 + group4) if interaction is not None else None,
                         subjects = [f'{s}{k}' for s, g in (('p', group1), ('p', group2), ('q', group3), ('q', group4)) for k in range(len(g))] if paired else None, covariates = covariates)
            design, hypothesis, layout = _group_design(**model)
    dag = df_org.attrs.pop('motif_dag', None)  # pandas deep-copies attrs into every frame derived from df_org, which for a glycoproteomics composition DAG cost 0.3 s per copy
    motif_parts = df_org.attrs.pop('motif_parts', {})
    absent_rows, censor = df_org.attrs.pop('absent', None), df_org.attrs.pop('censor', None)
    constant = df_org.attrs.pop('constant', [])
    scale_var = df_org.attrs.pop('scale_var', 0)
    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(len(quad) if formula is None else layout['n'])
    if not monte_carlo:
        df_org = df_org.loc[df.index]
    glycans = df.index.tolist()
    const = np.isin(glycans, constant)
    variances = [0] * len(glycans)
    mean_abundance = df_org.mean(axis = 1)
    df_a, df_b = df[group1], df[group2]
    if sets:
        # Motif/sequence set enrichment
        clusters = create_correlation_network(df.drop(index = constant, errors = 'ignore').T, set_thresh)
        glycans, mean_abundance_c, pvals, log2fc, levene_pvals, effect_sizes, variances, equivalence_pvals = [], [], [], [], [], [], [], []
        # Testing differential expression of each set/cluster
        for cluster in clusters:
            if len(cluster) > 1:
                cluster = [g for g in df.index if g in cluster]  # a set iterates in string-hash order, which changes with every interpreter, so the member order, and with it the multivariate statistics down to the last bits, was not reproducible even with random_state
                glycans.append(cluster)
                gp1, gp2 = df_a.loc[cluster, :], df_b.loc[cluster, :]
                mean_abundance_c.append(mean_abundance.loc[cluster].mean())
                log2fc.append(((gp2.values - gp1.values).mean(axis = 1)).mean() if paired else (
                            gp2.mean(axis = 1) - gp1.mean(axis = 1)).mean())
                # Hotelling's T^2 test for multivariate comparisons
                pvals.append(hotellings_t2(gp1.T.values, gp2.T.values, paired = paired)[1])
                levene_pvals.append(np.mean(_levene_pvalues(gp2.to_numpy(), gp1.to_numpy())))
                # Calculate Mahalanobis distance as measure of effect size for multivariate comparisons
                effect_sizes.append(mahalanobis_distance(gp1, gp2, paired = paired))
                equivalence_pvals.append(np.nan)
                if effect_size_variance:
                    variances.append(mahalanobis_variance(gp1, gp2, paired = paired, random_state = random_state))
        if not glycans:
            print(f"No set of two or more glycans correlates above set_thresh = {set_thresh}, so there is no set to test; lower set_thresh or run with sets = False.")
        mean_abundance = mean_abundance_c
        const = np.zeros(len(glycans), bool)
    else:
        log2fc = np.nanmean(df_b.values - df_a.values, axis = 1) if paired and len(df_a.columns) == len(df_b.columns) else (
                    df_b.mean(axis = 1) - df_a.mean(axis = 1))
        if monte_carlo:
            # A floor has no spread and no log-ratio to compare, so an absent feature is tested on its detection, in every instance
            absent = np.isin(glycans, absent_rows.index) if absent_rows is not None else np.zeros(len(glycans), bool)
            fixed = np.full(len(glycans), np.nan)
            fixed[const] = 1.0
            if absent.any():
                cut = len(group1)
                fixed[absent], h_det = detection_test(absent_rows.loc[np.array(glycans)[absent], group1 + group2].to_numpy(), [list(range(cut)), list(range(cut, cut + len(group2)))],
                                                      paired = paired, random_state = random_state)
            pvals, corrpvals, effect_sizes = perform_tests_monte_carlo(df_a, df_b, paired = paired, alpha = alpha, fixed_pvals = fixed if absent.any() or const.any() else None)
            if absent.any():
                effect_sizes[absent] = h_det
            effect_sizes[const] = 0.0
            significance = [cp < alpha for cp in corrpvals]
            equivalence_pvals = [1.0] * len(pvals)
            levene_pvals = [1.0] * len(pvals)
        elif formula is not None or interaction is not None or covariates is not None or (moderate_variance and len(df) > 1):
            # One linear model of every feature: its contrast (or one-df term) against residual variances shrunk toward the containment neighborhood, which stabilizes the small samples typical of glycomics without touching the effect sizes
            inv = np.flatnonzero(layout['involved'])
            sizes = [layout['units'][c] for c in inv]
            mixed = paired and formula is None and moderate_variance  # pairs are tested with a random intercept each, whose variance between pairs informs the one within them
            res = _model_tests(df[quad].to_numpy(dtype = float), *(_group_design(**model, random = True) if mixed else (design, hypothesis, layout)), spec = spec, neighbors = dag_neighbors(glycans, dag), moderate = moderate_variance, scale_var = scale_var,
                               treat = min_change if motifs and not glycoproteomics and layout['C'] is not None and min(sizes) >= 6 else None)  # a slope is a change per unit, on no scale min_change could be compared with
            units = _linear_fit(df[quad].to_numpy(dtype = float), design, hypothesis = hypothesis) if mixed else res  # the effect size and the equivalence margin of pairs stay in standard deviations of their differences
            log2fc, pvals, s2, dfr, sd = res['est'][:, 0], list(res['p']), res['s2'], res['dfr'], units['sd']
            design['pool'] = res.get('pool')  # what the whole table says about the variance between and within subjects, for the tests of its parts
            # A floor has no spread and no log-ratio to compare, so an absent feature is tested on its detection (or, across more cells, with its undetected values censored below their sample's lowest detected one), with no equivalence or variance test
            absent = np.isin(glycans, absent_rows.index) if absent_rows is not None else np.zeros(len(glycans), bool)
            got = _absent_tests(df.loc[np.array(glycans)[absent], quad].to_numpy(), absent_rows.loc[np.array(glycans)[absent], quad].to_numpy(),
                                None if censor is None else censor.loc[np.array(glycans)[absent], quad].to_numpy(), design = design, layout = layout, random_state = random_state) if absent.any() else None
            absent &= got is not None
            for i, p in zip(np.flatnonzero(absent), got[0] if got is not None else []):
                pvals[i] = p
            for i in np.flatnonzero(const):
                pvals[i] = 1.0
            # Equivalence: two one-sided tests of the estimate against 0.2 residual standard deviations of the units fit (with a random effect, of a sample), as get_equivalence_test does for one difference
            equivalence_pvals = np.full(len(glycans), np.nan)
            todo = (np.array(pvals) > alpha) & ~absent & ~const & np.isfinite(s2) & (dfr > 0) & (layout['C'] is not None)
            if todo.any():
                margin, se_e = 0.2 * sd[todo], np.maximum(np.sqrt((s2[todo] + scale_var) * res['var'][todo]), 1e-300)
                equivalence_pvals[todo] = np.maximum(stdtr(dfr[todo], -(log2fc[todo] + margin) / se_e), stdtr(dfr[todo], (log2fc[todo] - margin) / se_e))
            valid = ~np.isnan(equivalence_pvals)
            equivalence_pvals[valid] = correct_multiple_testing(equivalence_pvals[valid], alpha)[0] if valid.any() else []
            equivalence_pvals[np.isnan(equivalence_pvals)] = 1.0
            # Levene's test across the cells compared, on the values without their covariate part: for two cells as for two groups, else a one-way ANOVA on absolute deviations from the cell medians
            _, _, code, adj = _per_subject(design, layout['code'], res['adjusted'])
            if len(inv) == 2:
                levene_pvals = _levene_pvalues(adj[:, code == inv[1]], adj[:, code == inv[0]])
            elif len(inv) > 2:
                dev = [np.abs(adj[:, code == c] - np.nanmedian(adj[:, code == c], axis = 1, keepdims = True)) for c in inv]
                ng = np.column_stack([np.isfinite(d).sum(axis = 1) for d in dev])
                means = np.column_stack([np.nanmean(d, axis = 1) for d in dev])
                grand = np.nansum(np.hstack(dev), axis = 1) / ng.sum(axis = 1)
                ssb_l, ssr_l, dfr_l = (ng * (means - grand[:, None]) ** 2).sum(axis = 1), sum(np.nansum((d - means[:, [k]]) ** 2, axis = 1) for k, d in enumerate(dev)), ng.sum(axis = 1) - len(inv)
                flat = ~(ssr_l > 1e-12 * np.maximum(np.nanmax(np.abs(adj[:, np.isin(code, inv)]), axis = 1), 1.0) ** 2)  # deviations that are flat, or differ only by floating-point noise, would make F infinite and p exactly 0
                with np.errstate(divide = 'ignore', invalid = 'ignore'):
                    levene_pvals = np.where(flat, 1.0, fdtrc(len(inv) - 1, dfr_l, ssb_l / (len(inv) - 1) / (ssr_l / dfr_l)))
            else:
                levene_pvals = np.ones(len(glycans))
            levene_pvals[absent | const] = 1.0
            # The effect size is the estimate over the residual standard deviation of the units fit (Cohen's d, or d_z for the differences within pairs; with a random effect Cohen's d, over the standard deviation of a sample between and within subjects together), with the variance of Cohen's d for a contrast of the cells
            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                effect_sizes = np.where(sd < 1e-6, np.where(np.abs(log2fc) <= 1e-6, 0.0, np.copysign(np.inf, log2fc)), log2fc / np.where(sd < 1e-6, 1, sd))
                variances = np.where(sd < 1e-6, 0.0, units['var'] / units['scale'] + np.where(sd < 1e-6, 0, effect_sizes) ** 2 / (2 * units['n']))
            if absent.any():
                effect_sizes[absent], variances[absent] = got[2], sum(1 / n for n in sizes)
            effect_sizes[const], variances[const] = 0.0, 0.0
        else:
            A, B = df_a.values, df_b.values
            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                if paired:
                    D, nd = B - A, np.isfinite(B - A).sum(axis = 1)
                    stat, dfw = np.nanmean(D, axis = 1) / np.sqrt((np.nanvar(D, axis = 1, ddof = 1) + 2 * scale_var) / nd), nd - 1
                else:
                    na, nb = np.isfinite(A).sum(axis = 1), np.isfinite(B).sum(axis = 1)
                    va, vb = (np.nanvar(A, axis = 1, ddof = 1) + scale_var) / na, (np.nanvar(B, axis = 1, ddof = 1) + scale_var) / nb
                    stat, dfw = (np.nanmean(B, axis = 1) - np.nanmean(A, axis = 1)) / np.sqrt(va + vb), (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
            pvals = list(2 * stdtr(np.where(np.isnan(dfw), 1., dfw), -np.abs(stat)))  # constant groups that differ have no spread left to compare: p = 0
            # A floor has no spread and no log-ratio to compare, so an absent feature is tested on its detection, with no equivalence or variance test
            absent = np.isin(glycans, absent_rows.index) if absent_rows is not None else np.zeros(len(glycans), bool)
            if absent.any():
                cut = len(group1)
                p_det, h_det = detection_test(absent_rows.loc[np.array(glycans)[absent], group1 + group2].to_numpy(), [list(range(cut)), list(range(cut, cut + len(group2)))],
                                          paired = paired, random_state = random_state)
                for i, p in zip(np.flatnonzero(absent), p_det):
                    pvals[i] = p
            for i in np.flatnonzero(const):
                pvals[i] = 1.0
            equivalence_pvals = np.full(len(A), np.nan)
            todo = (np.array(pvals) > alpha) & ~absent & ~const
            if todo.any():
                equivalence_pvals[todo] = get_equivalence_test(A[todo], B[todo], paired = paired, scale_var = scale_var)
            valid = ~np.isnan(equivalence_pvals)
            equivalence_pvals[valid] = correct_multiple_testing(equivalence_pvals[valid], alpha)[0] if valid.any() else []
            equivalence_pvals[np.isnan(equivalence_pvals)] = 1.0
            levene_pvals = _levene_pvalues(B, A)
            levene_pvals[absent | const] = 1.0
            effect_sizes, variances = cohen_d(B, A, paired = paired) if len(A) else ([0] * len(glycans),
                                                                                     [0] * len(glycans))
            if absent.any():
                effect_sizes, variances = np.array(effect_sizes, dtype = float), np.array(variances, dtype = float)
                effect_sizes[absent], variances[absent] = h_det, 1 / len(group1) + 1 / len(group2)
            if const.any():
                effect_sizes, variances = np.array(effect_sizes, dtype = float), np.array(variances, dtype = float)
                effect_sizes[const], variances[const] = 0.0, 0.0
    log2fc = np.where(const, 0.0, log2fc) if const.any() else log2fc
    # Multiple testing correction
    if not monte_carlo and pvals:
        if grouped_BH:
            grouped_glycans, grouped_pvals = select_grouping(df[case], df[control], glycans, pvals, paired = paired,
                                                             grouped_BH = grouped_BH, dag = dag if motifs or glycoproteomics else None)
            corrpvals, significance_dict = TST_grouped_benjamini_hochberg(grouped_glycans, grouped_pvals, alpha)
            corrpvals = [corrpvals[g] for g in glycans]
            corrpvals = [p if p >= pvals[i] else pvals[i] for i, p in enumerate(corrpvals)]
            significance = [significance_dict[g] for g in glycans]
        else:
            corrpvals, significance = np.ones(len(pvals)), np.zeros(len(pvals), bool)
            corrpvals[~const], significance[~const] = correct_multiple_testing(np.asarray(pvals)[~const], alpha)
            if motifs and not sets and not glycoproteomics and dag is not None:
                significance[~const] = implied_by_containment(np.asarray(pvals)[~const], significance[~const], np.asarray(glycans)[~const].tolist(), dag, np.asarray(log2fc, dtype = float)[~const, None])
        levene_pvals = bh_adjust(levene_pvals, alpha)
    elif monte_carlo:
        pass
    else:
        corrpvals, significance = [1] * len(glycans), [False] * len(glycans)
    df_out = GlycoDataFrame(pd.DataFrame(list(
        zip(glycans, mean_abundance, log2fc, pvals, corrpvals, significance, levene_pvals, effect_sizes,
            equivalence_pvals)),
        columns = ['Glycan', 'Mean abundance', 'Log2FC', 'p-val', 'corr p-val',
                   'significant', 'corr Levene p-val', 'Effect size',
                   'Equivalence p-val']),
        contrasts = in_contrasts, paired = paired, name = in_name, provenance = in_prov)
    df_out['significant'] = df_out['significant'].astype('bool')
    if effect_size_variance:
        df_out['Effect size variance'] = list(variances)
    if (motifs or glycoproteomics) and not sets and not monte_carlo and dag is not None and not df.empty:
        for k, v in _model_decomposition(df_org, df, design, hypothesis, layout, spec, dag, motif_parts, scale_var, alpha, df_out['Glycan'].tolist(), top = top_explained, random_state = random_state).items():
            df_out[k] = v
    df_out.attrs.update(
        {'alpha': alpha, 'n': len(quad), 'test': (('moderated ' if moderate_variance and len(glycans) > 1 else '') + f't-test of {hypothesis[2]}') if formula is not None else ('moderated ' if moderate_variance and len(glycans) > 1 else '') + 't-test of the interaction' + (' of paired changes' if paired else '') + (' with covariates' if covariates is not None else '') if interaction is not None else "Hotelling's T2" if sets else ("moderated " if moderate_variance and not monte_carlo and len(glycans) > 1 else "Welch's " if not paired and covariates is None else "") + ("paired t-test" if paired else "t-test") + (" with covariates" if covariates is not None else ""),
         'transform': df_org.attrs.get('transform', transform), 'paired': paired, 'dataset': in_name, 'provenance': in_prov})
    if glycoproteomics:
        df_site = get_glycoform_diff(df_out, alpha = alpha, level = level)
        df_site.attrs[
            'glycoforms'] = df_out  # aggregating to glycosites drops the per-glycoform decomposition, so we keep it reachable
        return df_site
    else:
        return df_out.dropna(subset = ['Log2FC', 'p-val']).sort_values(by = ['corr p-val', 'p-val'])


def _read_results(df_res: pd.DataFrame | str | Path # results of an analysis function, or a .csv, .tsv, or Excel file of them
                  ) -> pd.DataFrame: # the results table
    "Reads the input of the plotting functions for differential expression results"
    if not isinstance(df_res, (str, Path)):
        return df_res
    ext = Path(df_res).suffix.lower()
    return pd.read_csv(df_res) if ext == '.csv' else pd.read_csv(df_res, sep = '\t') if ext == '.tsv' else pd.read_excel(df_res)


def get_pval_distribution(
        df_res: pd.DataFrame | str | Path,  # Output DataFrame from get_differential_expression
        filepath: str | Path = '',  # Path to save plot
        title: str | None = None  # Plot title; None for none, as before
) -> None:
    "Creates histogram of p-values from differential expression analysis"
    df_res = _read_results(df_res)
    # make plot
    fig, ax = subplots()
    ax.hist(df_res['p-val'], bins = 'auto', color = 'a1', frequency = True)
    ax.set(xlabel = 'p-values', ylabel = 'Frequency', title = '' if title is None else title)
    # save to file
    finish(fig, filepath = filepath)


def get_ma(
        df_res: pd.DataFrame | str | Path,  # Output DataFrame from get_differential_expression; glycosite-level results are plotted per glycoform
        log2fc_thresh: int = 1,  # Log2FC threshold for highlighting
        sig_thresh: float | None = None,  # Significance threshold for highlighting; defaults to the sample-size-adjusted alpha stored on the results
        filepath: str | Path = '',  # Path to save plot
        title: str | None = None,  # Plot title; default: the dataset name the analysis stamped on df_res, '' for none
        interactive: bool = False  # An SVG file, and the plot inline in a notebook, answer the mouse: each point's glycan and values, and the same glycan in every other interactive figure
) -> None:
    "Generates MA plot (mean abundance vs log2 fold change) from differential expression results"
    df_res = _read_results(df_res)
    if 'Log2FC' not in df_res.columns and 'glycoforms' in df_res.attrs:
        df_res = df_res.attrs['glycoforms']  # glycoproteomics results are per glycosite, without abundances or fold changes; the glycoform table they were built from has both
    if sig_thresh is None:
        sig_thresh = df_res.attrs.get('alpha', 0.05)
    # Create masks for significant and non-significant points
    sig_mask = (abs(df_res['Log2FC']) > log2fc_thresh) & (df_res['corr p-val'] < sig_thresh)
    fig, ax = subplots()
    x, y = df_res['Mean abundance'].values, df_res['Log2FC'].values
    labels = (df_res['Glycan'] if 'Glycan' in df_res.columns else df_res.index).astype(str).values
    ax.scatter(x[~sig_mask], y[~sig_mask], color = 'a3', s = 20, names = labels[~sig_mask])
    ax.scatter(x[sig_mask & (y > 0)], y[sig_mask & (y > 0)], color = 'a1', alpha = 0.9, s = 30, names = labels[sig_mask & (y > 0)])
    ax.scatter(x[sig_mask & (y <= 0)], y[sig_mask & (y <= 0)], color = 'b1', alpha = 0.9, s = 30, names = labels[sig_mask & (y <= 0)])
    ax.axhline(0)
    ax.set(xlabel = 'Mean Abundance', ylabel = 'Log2FC',
           title = df_res.attrs.get('dataset', '') if title is None else title)
    # save to file
    finish(fig, filepath = filepath, interactive = interactive)


def get_volcano(
        df_res: pd.DataFrame | str | Path,  # DataFrame from get_differential_expression with columns [Glycan, Log2FC, p-val, corr p-val]
        y_thresh: float | None = None,  # Corrected p threshold for labeling; default: alpha stamped by the analysis function, else 0.05
        x_thresh: float = 0,  # Absolute x metric threshold for labeling
        n: int | None = None,  # Sample size for Bayesian-Adaptive Alpha
        label_changed: bool = True,  # Label significant points
        x_metric: str = 'Log2FC',  # x-axis metric: 'Log2FC' or 'Effect size'; glycosite-level results (glycoproteomics) have no Log2FC and use Effect size
        annotate_volcano: bool = True,  # Label significant glycans with their SNFG drawings instead of text
        filepath: str | Path = '',  # Path to save plot
        title: str | None = None,  # Plot title; default: the dataset name the analysis stamped on df_res, '' for none
        highlight: list[str] | None = None,  # Glycans (or glycosites) to keep in full shade, with their drawings, while everything else recedes toward the page in its own hue
        interactive: bool = False,  # An SVG file, and the plot inline in a notebook, answer the mouse: each point's glycan and values, its drawing lit up with it, and the same glycan in every other interactive figure
        **kwargs: Any  # Keyword args passed to viscose's scatter: s, alpha, marker, edge
) -> None:  # Displays or saves the volcano plot
    "Creates volcano plot showing -log10(FDR-corrected p-values) vs Log2FC or effect size"
    kwargs.pop('color', None)
    kwargs.pop('hue', None)
    check_kwargs(kwargs, 'get_volcano', ('s', 'alpha', 'marker', 'edge'))
    kwargs = {'s': 25, 'alpha': 0.85, **kwargs}
    df_res = _read_results(df_res)
    df_res = df_res.copy()
    if x_metric == 'Log2FC' and 'Log2FC' not in df_res.columns and 'Effect size' in df_res.columns:
        x_metric = 'Effect size'  # get_differential_expression on glycoforms returns one row per glycosite, with a mean effect size but no fold change
    p = df_res['corr p-val'].to_numpy(dtype = float)
    df_res['corr p-val'] = np.where(p == 0, p[p > 0].min() if (p > 0).any() else 1e-300, p)  # an underflowed 0 (from a site combined by an older release) has an infinite -log10, which no axis can show and the SNFG scaling divides by
    df_res['log_p'] = -np.log10(df_res['corr p-val'].values)
    x = df_res[x_metric].values
    y = df_res['log_p'].values
    if df_res.index.name == "Glycan": df_res.reset_index(inplace = True)
    labels = df_res['Glycan'].to_numpy() if 'Glycan' in df_res.columns else df_res['Glycosite'].to_numpy()
    # set y_thresh based on sample size via Bayesian-Adaptive Alpha Adjustment
    if y_thresh is None:
        y_thresh = get_alphaN(n) if n else df_res.attrs.get('alpha', 0.05)
    # Make plot
    sig = (y > -np.log10(y_thresh)) & (np.abs(x) > x_thresh)  # the hits the threshold lines frame and label_changed labels
    # SNFGs crowd sooner than text, so with many or long glycans the page grows, which spares viscose shrinking them
    grow = max(1.0, (sum(map(len, labels[sig])) / 1200) ** 0.5) if annotate_volcano and label_changed else 1.0
    fig, ax = subplots(figsize = (6.4 * grow, 4.8 * grow))
    ax.scatter(x[~sig], y[~sig], color = 'a3', names = labels[~sig], **kwargs)
    ax.scatter(x[sig & (x <= 0)], y[sig & (x <= 0)], color = 'b1', names = labels[sig & (x <= 0)], **kwargs)
    ax.scatter(x[sig & (x > 0)], y[sig & (x > 0)], color = 'a1', names = labels[sig & (x > 0)], **kwargs)
    heading = df_res.attrs.get('dataset', '') if title is None else title
    ax.set(xlabel = x_metric, ylabel = '-log10(corr p-val)', title = heading)
    ax.axhline(-np.log10(y_thresh))
    ax.axvline(x_thresh)
    ax.axvline(-x_thresh)
    # Labels: SNFG drawings wherever they name glycans, which viscose places around the points and the other drawings
    # (glycosites stay text), or plain text
    if label_changed:
        for i in np.where(sig)[0]:
            ax.annotate(labels[i], (x[i], y[i]), **({'glyph': 'glycan', 'spread': True} if annotate_volcano else
                                                    {'size': 8, 'va': 'baseline'}))
    if highlight is not None:
        ax.highlight(highlight)
    # The plot in its own terms, which every file of it carries as alt text: how many rise and fall past the thresholds,
    # and the largest changes each way
    noun = ('glycosites' if 'Glycosite' in df_res.columns else 'glycoforms' if all(GLYCOFORM_ID.fullmatch(str(v)) for v in labels) else
            'glycans' if all('(' in str(v) or is_composition(str(v)) for v in labels) else 'features')
    named = lambda idx: ', '.join(f'{labels[i]} ({x[i]:+.2f})' for i in idx)
    ups, downs = np.where(sig & (x > 0))[0], np.where(sig & (x <= 0))[0]
    fig.alt_text = (f"{heading + ': v' if heading else 'V'}olcano plot of {len(x):,} {noun}, {x_metric} against "
                    f"-log10 corrected p. {f'{len(ups):,} up and {len(downs):,} down' if sig.any() else 'None'} past "
                    f"corrected p < {y_thresh:.3g}"
                    + (f" and |{x_metric}| > {x_thresh:g}" if x_thresh else '') + '.'
                    + (f" Largest increases: {named(ups[np.argsort(-x[ups])][:3])}." if len(ups) else '')
                    + (f" Largest decreases: {named(downs[np.argsort(x[downs])][:3])}." if len(downs) else '')
                    + (f" Highlighted: {', '.join(map(str, highlight))}." if highlight else ''))
    finish(fig, filepath = filepath, interactive = interactive)


@_abundance_input('df')
def get_glycanova(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1) and abundance values in columns
        groups: list[Any] | None = None,  # Group labels for samples (e.g., [1,1,1,2,2,2,3,3,3]); inferred from a GlycoDataFrame's contrasts if omitted
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        motifs: bool = False,  # Analyze motifs instead of sequences; per glycosite (protein_site_motif) for glycoproteomics data
        feature_set: str | list[str] = ['exhaustive', 'known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        min_samples: float = 0.1,  # Min fraction (0-1) of non-zero samples required
        posthoc: bool = True,  # Perform Tukey's HSD test post-hoc (pairwise Fisher tests with Holm for features absent from a whole group)
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"; None auto-decides
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, added to the variance of the tests
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        moderate_variance: bool = True,  # Empirical-Bayes variance moderation, with the containment DAG as the prior neighborhood
        glycoproteomics: bool | None = None,  # Whether rows are glycoforms from glycoproteomics instead of glycans; default: whenever every row label is protein_site_glycan
        min_change: float = 0.03,  # log2 change a motif's moderated F test (or ANCOVA) is held against (TREAT, McCarthy and Smyth 2009) when the two largest groups have 6 samples or more; Welch's ANOVA (moderate_variance = False) takes none; 0 tests against no change
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        top_explained: int | None = 5,  # How many contexts to name in 'Explained by', those whose share of the parent moved most; None names all of them
        covariates: pd.DataFrame | pd.Series | dict | None = None,  # per-sample nuisance variables indexed by sample name (e.g., secretor status, sex, age, batch); the groups are tested by ANCOVA, post-hoc tests on covariate-adjusted values
        interaction: list[Any] | None = None,  # labels of a second factor per sample, crossed with groups (e.g., treatment, with timepoints as groups): tests whether the differences between the groups depend on it (the groups-by-factor interaction, given both main effects) instead of the groups themselves; post-hoc tests are then the difference in differences of every two groups between every two factor levels
        formula: str | None = None,  # an R-style model of the samples' metadata, instead of groups, covariates, and interaction (e.g., '~ timepoint * treatment + age', '~ subject + timepoint' for repeated measures, or '~ group * timepoint + (1 | subject)' where the subjects differ between groups): every sample that metadata describes is fit, and test is tested
        test: Any = None,  # with formula, what the F test tests: a term (e.g., 'timepoint', 'timepoint:treatment'), or several comparisons as a list of contrasts; default: the first term (beside a factor that pairs samples)
        metadata: pd.DataFrame | None = None  # with formula, the per-sample variables, indexed by sample name; default: the frame's metadata
) -> tuple[GlycoDataFrame, dict[str, pd.DataFrame]]:  # (ANOVA results with F-stats and omega-squared effect sizes (Cramer's V for features absent from a whole group; with interaction or formula, partial omega squared, and for absent features the largest difference in differences of Cohen's h), and the decomposition of every parent as in get_differential_expression, with each context's share change as the spread of its group means (with interaction, its largest difference in differences); post-hoc results: Tukey's HSD between the levels of a tested factor, or the difference in differences for an interaction of two)
    "Performs one-way ANOVA (or the test of a two-way interaction, or of any term of a formula of the samples' metadata) with omega-squared effect size calculation and optional Tukey's HSD post-hoc testing on glycomics data across multiple groups"
    random_state = 0 if random_state is None else random_state
    if formula is not None:
        if groups is not None or covariates is not None or interaction is not None:
            raise ValueError("formula describes the samples by their metadata, so it replaces groups, covariates, and interaction; leave those out.")
        design, hypothesis, layout, spec, samples, group1, group2, paired = _formula_setup(df, metadata, formula, test, False)
        gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
        df, df_org, _, _ = preprocess_data(df if group2 else df[[gcol] + samples], group1 = group1, group2 = group2, experiment = "diff" if group2 else "anova", motifs = motifs, impute = impute, glycoproteomics = glycoproteomics,
                                           min_samples = min_samples, transform = transform, feature_set = feature_set, paired = paired, gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs,
                                           random_state = random_state)
        back = {}
    else:
        if groups is None and isinstance(df, GlycoDataFrame) and df._contrasts:
            groups = list(df.groups)
            df = df[[df._glycan_col or df.columns[0]] + [c for c in df.columns if c in df._contrasts]]  # the labels only cover the contrast columns, and preprocess_data pairs them with columns by position
        if not groups:
            raise ValueError(
                "No groups given: pass groups as a list of per-sample labels; groups are only inferred automatically from a GlycoDataFrame that carries contrasts.")
        if interaction is not None:
            if len(interaction) != len(groups):
                raise ValueError(f"interaction takes one factor label per sample, like groups; got {len(interaction)} labels for {len(groups)} samples.")
            gaps = [(a, b) for a in dict.fromkeys(groups) for b in dict.fromkeys(interaction) if not any(g == a and f == b for g, f in zip(groups, interaction))]
            if len(set(groups)) < 2 or len(set(interaction)) < 2 or gaps:
                raise ValueError(f"An interaction needs two or more groups, two or more factor levels, and samples for every group at every level{f'; none for (group, level) {gaps[:5]}' if gaps else ''}.")
        elif len(set(groups)) < 3:
            raise ValueError(
                "You have fewer than three groups. We suggest get_differential_expression for those cases. ANOVA is for >= three groups.")
        df, df_org, _, _ = preprocess_data(df, group1 = groups if interaction is None else [f'{g}\x00{f}' for g, f in zip(groups, interaction)], group2 = [], experiment = "anova", motifs = motifs, impute = impute,
                                           glycoproteomics = glycoproteomics,
                                           min_samples = min_samples, transform = transform, feature_set = feature_set,
                                           gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs,
                                           random_state = random_state)
        # the groups as the linear model of a formula, group (and factor) as its variables; post-hoc tables name the labels as given
        samples, spec, paired = df.columns.tolist(), 'group:factor' if interaction is not None else 'group', False
        design, hypothesis, layout = _group_design(samples, groups, spec, factor = interaction, covariates = covariates)
        back = {('group', str(x)): x for x in np.unique(np.asarray(groups)).tolist()} | ({('factor', str(x)): x for x in np.unique(np.asarray(interaction)).tolist()} if interaction is not None else {})
    absent_rows, censor = df_org.attrs.pop('absent', None), df_org.attrs.pop('censor', None)
    scale_var = df_org.attrs.get('scale_var', 0)
    posthoc_results = {}
    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(layout['n'])
    Y, code, C, term = df[samples].to_numpy(dtype = float), layout['code'], layout['C'], layout['term']
    inv, levels = np.flatnonzero(layout['involved']), design['levels']
    one, two_way = term is not None and len(term) == 1 and term[0] in levels, term is not None and len(term) == 2 and set(term) <= set(levels)
    if formula is not None or covariates is not None or interaction is not None or (moderate_variance and len(Y) > 1):
        # The term's sum of squares in the linear model (given the covariates; for an interaction, given both main effects) over residual variances shrunk toward the containment neighborhood, which stabilizes the F test without touching the effect sizes
        sizes, units, treat = sorted(int((code == c).sum()) for c in inv), sorted(layout['units'][c] for c in inv), None
        if motifs and not glycoproteomics and min_change:
            if one and len(sizes) > 1 and units[-2] >= 6:  # the two smallest groups min_change apart and the rest midway, which for two groups is the two-sided test
                treat = (sizes[0] + sizes[1]) * (min_change / 2) ** 2
            elif two_way and units[0] >= 6:  # a difference in differences of min_change between the four smallest cells
                treat = min_change ** 2 / sum(1 / n for n in sizes[:4])
        res = _model_tests(Y, design, hypothesis, layout, spec = spec, neighbors = dag_neighbors(df.index.tolist(), df_org.attrs.get('motif_dag')), moderate = moderate_variance, scale_var = scale_var, treat = treat, t = False)
        p_values, f_values, X, design['pool'] = res['p'], res['stat'], res['adjusted'], res.get('pool')
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            denom = res['ssh'] + (res['n'] - res['q']) * res['s2']
            effect_sizes = pd.Series(np.divide(res['ssh'] - res['q'] * res['s2'], denom, out = np.where(np.isnan(denom), np.nan, 0.0), where = denom > 0), index = df.index)  # partial omega squared, which for one factor alone is omega squared; a feature without any variance has none
    else:  # computed only here, since the moderated F replaces it
        garr = np.asarray(groups)
        f_values, p_values = _welch_anova([Y[:, garr == g] for g in np.unique(garr)], scale_var = scale_var)
        effect_sizes, X = omega_squared(df, groups), Y
    absent = np.isin(df.index, absent_rows.index) if absent_rows is not None else np.zeros(len(df), bool)
    got = _absent_tests(df.loc[df.index[absent], samples].to_numpy(), absent_rows.loc[df.index[absent], samples].to_numpy(), None if censor is None else censor.loc[df.index[absent], samples].to_numpy(),
                        design = design, layout = layout, random_state = random_state) if absent.any() else None
    absent &= got is not None
    if absent.any():  # by detection, Cramer's V; on the log-ratio scale, censored below each sample's lowest detected value, partial omega squared from its F, h (F - 1) / (h (F - 1) + N)
        p_values, f_values = np.array(p_values, dtype = float), np.array(f_values, dtype = float)
        p_values[absent] = got[0]
        if got[1] is None:
            v_det = got[2]
        else:
            f_values[absent] = got[1]
            v_det = got[3] * (got[1] - 1) / (got[3] * (got[1] - 1) + sum(layout['units']))
    const = np.isin(df.index, df_org.attrs.get('constant', []))
    f_values, p_values = np.where(const, 0.0, f_values), np.where(const, 1.0, p_values)
    df_out = GlycoDataFrame(list(zip(df.index, f_values, p_values)), columns = ["Glycan", "F statistic", "p-val"])
    dag = df_org.attrs.get('motif_dag') if motifs or glycoproteomics else None
    if grouped_BH:
        grouped_glycans, grouped_pvals = select_grouping(df, df, df_out['Glycan'].tolist(), df_out['p-val'].tolist(),
                                                         grouped_BH = grouped_BH, dag = dag)
        corrpvals, significance_dict = TST_grouped_benjamini_hochberg(grouped_glycans, grouped_pvals, alpha)
        corrpvals = [corrpvals[g] for g in df_out['Glycan']]
        corrpvals = [p if p >= df_out['p-val'].iloc[i] else df_out['p-val'].iloc[i] for i, p in enumerate(corrpvals)]
        significance = [significance_dict[g] for g in df_out['Glycan']]
    else:
        corrpvals, significance = np.ones(len(df_out)), np.zeros(len(df_out), bool)
        corrpvals[~const], significance[~const] = correct_multiple_testing(df_out['p-val'].to_numpy()[~const], alpha)
        if motifs and not glycoproteomics and dag is not None:
            # the direction of the test: the cell means it compares, as far as the hypothesis sees them (for one factor, around their mean; for an interaction of two, beyond their additive model)
            means = np.column_stack([np.nanmean(X[:, code == c], axis = 1) for c in inv])
            if one and len(layout['variables']) == 1:
                moved = means - means.mean(axis = 1, keepdims = True)
            elif two_way and set(term) == set(layout['variables']):
                M = means.reshape(len(X), len(levels[layout['variables'][0]]), -1)
                moved = (M - M.mean(axis = 2, keepdims = True) - M.mean(axis = 1, keepdims = True) + M.mean(axis = (1, 2), keepdims = True)).reshape(len(X), -1)
            else:
                moved = means @ np.linalg.pinv(C[:, inv]) @ C[:, inv] if C is not None else np.nan_to_num(res['est'])
            significance[~const] = implied_by_containment(df_out['p-val'].to_numpy()[~const], significance[~const], df_out['Glycan'].to_numpy()[~const].tolist(), dag, moved[~const])
    df_out['corr p-val'] = corrpvals
    df_out['significant'] = significance
    sig = np.flatnonzero(np.asarray(significance, dtype = bool))
    if posthoc and len(sig) and one:
        # Tukey's HSD between the levels of the tested factor (over the other cell variables), from the model's pairwise comparisons, as scipy.stats.tukey_hsd does for one factor, except that the studentized range is only integrated for the pairs reported, by _studentized_range_sf instead of scipy's adaptive integrals (13 ms per pair, 99% of many-group runs), and its critical value, which depends only on the design, once per design; pairwise Fisher tests with Holm for features absent from a whole group
        v = term[0]
        lv = [x for x in levels[v] if any(layout['cells'][c][layout['variables'].index(v)] == x for c in inv)]
        iu, lab = list(combinations(range(len(lv)), 2)), design['data'][v].astype(str).to_numpy()
        members = [np.flatnonzero(lab == x) for x in lv]
        fits = [_model_tests(Y[sig], design, _hypothesis(design, (v, lv[b], lv[a])), layout, spec = (v, lv[b], lv[a])) for a, b in iu]
        srd = {}
        for j, i in enumerate(sig):
            glycan = df.index[i]
            if absent[i]:
                _, who, level, det = _per_subject(design, np.array([lv.index(x) if x in lv else -1 for x in lab]), absent_rows.loc[[glycan], samples].to_numpy(dtype = float))
                pv = np.array([detection_test(det > 0, [np.flatnonzero(level == a).tolist(), np.flatnonzero(level == b).tolist()], paired = np.array_equal(who[level == a], who[level == b]))[0][0] for a, b in iu])
                order = np.argsort(pv)
                holm = np.empty(len(pv))
                holm[order] = np.minimum(np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order]), 1)
                posthoc_results[glycan] = pd.DataFrame([{'group1': back.get((v, lv[a]), lv[a]), 'group2': back.get((v, lv[b]), lv[b]), 'meandiff': np.mean(X[i, members[b]]) - np.mean(X[i, members[a]]), 'p-adj': holm[k], 'lower': np.nan,
                                                         'upper': np.nan, 'reject': holm[k] < alpha} for k, (a, b) in enumerate(iu)])
                continue
            if min(np.isfinite(Y[i, m]).sum() for m in members) < 2:
                continue  # Tukey's HSD has no nan_policy, so an unmeasured cell would turn every pairwise p-value into NaN
            est = np.array([f['est'][j, 0] for f in fits])
            se = np.sqrt(np.array([(f['s2'][j] + scale_var) * f['var'][j] for f in fits]) / 2)
            dof = min(f['dfr'][j] for f in fits)  # one for all pairs, except with a random effect in unbalanced data
            pv = _studentized_range_sf(np.abs(est) / se, len(lv), dof)
            if dof not in srd:
                srd[dof] = _studentized_range_isf(alpha, len(lv), dof)
            rad = srd[dof] * se
            posthoc_results[glycan] = pd.DataFrame([{'group1': back.get((v, lv[a]), lv[a]), 'group2': back.get((v, lv[b]), lv[b]), 'meandiff': est[k], 'p-adj': pv[k], 'lower': est[k] - rad[k],
                                                     'upper': est[k] + rad[k], 'reject': pv[k] < alpha} for k, (a, b) in enumerate(iu)])
    elif posthoc and len(sig) and two_way:
        # The contrasts an interaction of two factors is made of: the difference between two levels of the first at one level of the second minus the one at another, t-tests on the model's residual variance with
        # Bonferroni-adjusted p-values and intervals, or for a feature absent from a whole cell the censored test of the four cells, Holm-adjusted, without intervals
        va, vb = term
        quads = [(a1, a2, b1, b2) for a1, a2 in combinations(levels[va], 2) for b1, b2 in combinations(levels[vb], 2)]
        fits = [_model_tests(Y[sig], design, (list(range(design['X'].shape[1])), (np.array([1.0, -1.0, -1.0, 1.0]) @ _encode(design, {va: [a1, a1, a2, a2], vb: [b1, b2, b1, b2]})[0][:, design['kept']])[None], 'did'), layout)
                for a1, a2, b1, b2 in quads]
        la, lb = [design['data'][x].astype(str).to_numpy() for x in term]
        for j, i in enumerate(sig):
            glycan = df.index[i]
            did = np.array([f['est'][j, 0] for f in fits])
            if absent[i]:
                det = absent_rows.loc[[glycan], samples].to_numpy(dtype = float)
                first, _, _, det, val, cen = _per_subject(design, pd.factorize(pd.Series(list(zip(la, lb))))[0], det, np.where(det > 0, Y[[i]], np.nan), censor.loc[[glycan], samples].to_numpy())
                sub = [np.flatnonzero(np.isin(la[first], [a1, a2]) & np.isin(lb[first], [b1, b2])) for a1, a2, b1, b2 in quads]
                pv, rad = np.array([censored_interaction_test(np.nan_to_num(val[:, q]), det[:, q] > 0, cen[:, q], la[first][q], lb[first][q])[0][0] for q in sub]), np.full(len(quads), np.nan)
                order = np.argsort(pv)
                padj = np.empty(len(pv))
                padj[order] = np.minimum(np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order]), 1)
            else:
                se_q = np.sqrt(np.array([(f['s2'][j] + scale_var) * f['var'][j] for f in fits]))
                dof = min(f['dfr'][j] for f in fits)
                pv = 2 * stdtr(dof, -np.abs(did / se_q))
                rad = stdtrit(dof, 1 - alpha / (2 * len(quads))) * se_q
                padj = np.minimum(len(pv) * pv, 1)
            posthoc_results[glycan] = pd.DataFrame([{'group1': back.get((va, a1), a1), 'group2': back.get((va, a2), a2), 'factor1': back.get((vb, b1), b1), 'factor2': back.get((vb, b2), b2), 'meandiff': did[k], 'p-adj': padj[k],
                                                     'lower': did[k] - rad[k], 'upper': did[k] + rad[k], 'reject': padj[k] < alpha} for k, (a1, a2, b1, b2) in enumerate(quads)])
    df_out['significant'] = df_out['significant'].astype('bool')
    if absent.any():
        effect_sizes = effect_sizes.copy()
        effect_sizes[df.index[absent]] = v_det
    df_out['Effect size'] = effect_sizes.reindex(df_out['Glycan']).where(~const, 0.0).values
    # With no feature there is no transformed frame to read the per-sample offset off, so the residuals have no reference frame to land in
    if (motifs or glycoproteomics) and df_org.attrs.get('motif_dag') is not None and not df.empty:
        for k, v in _model_decomposition(df_org, df, design, hypothesis, layout, spec, df_org.attrs['motif_dag'], df_org.attrs.get('motif_parts', {}), scale_var, alpha, df_out['Glycan'].tolist(), top = top_explained, t = False,
                                         random_state = random_state).items():
            df_out[k] = v
    df_out.attrs.update({'alpha': alpha, 'n': len(samples), 'test': ('moderated ' if moderate_variance and len(Y) > 1 else '') + f'F test of {hypothesis[2]}' if formula is not None else
                         ('moderated ' if moderate_variance and len(Y) > 1 else '') + 'F test of the interaction' + (' with covariates' if covariates is not None else '') if interaction is not None else
                         ('moderated ' if moderate_variance and len(Y) > 1 else '') + 'ANCOVA' if covariates is not None else 'moderated ANOVA' if moderate_variance and len(Y) > 1 else "Welch's ANOVA", 'transform': df_org.attrs.get('transform', transform), 'paired': paired,
                         'dataset': df_org.attrs.get('dataset', ''), 'provenance': df_org.attrs.get('provenance', {})})
    return df_out.sort_values(by = 'corr p-val'), posthoc_results


def get_meta_analysis(
        effect_sizes: np.ndarray | list[float],  # List of Cohen's d/other effect sizes
        variances: np.ndarray | list[float],  # Associated variance estimates
        model: str = 'fixed',  # 'fixed' or 'random' effects model
        filepath: str = '',  # Path to save Forest plot
        study_names: list[str] = [],  # Names corresponding to each effect size
        full_output: bool = False,  # Return heterogeneity statistics (tau2, Q, I2) and leave-one-out pooling instead of just (effect, p-value)
        title: str | None = None  # Forest plot title; None for none, as before
) -> tuple[float, float] | dict:  # (combined effect size, two-tailed p-value), or the full result dict when full_output=True
    "Performs fixed/random effects meta-analysis using DerSimonian-Laird method for between-study variance estimation, with optional Forest plot visualization"
    res = meta_analysis(effect_sizes, variances, model = model, leave_one_out = full_output)
    effect_sizes, variances = np.array(effect_sizes), np.array(variances)
    combined_effect_size, p_value = res['effect'], res['p_val']
    # Check whether Forest plot should be constructed and saved
    if filepath:
        df_temp = pd.DataFrame(
            {'Study': study_names or [f'Study {i + 1}' for i in range(len(effect_sizes))], 'EffectSize': effect_sizes,
             'EffectSizeVariance': variances})
        # sort studies by effect size
        df_temp = df_temp.sort_values(by = 'EffectSize', key = abs, ascending = False)
        # calculate standard error
        standard_error = df_temp['EffectSizeVariance'].pow(.5)
        # calculate the confidence interval
        df_temp['lower'] = df_temp['EffectSize'] - 1.96 * standard_error
        df_temp['upper'] = df_temp['EffectSize'] + 1.96 * standard_error
        # Create a new figure and a axes to plot on
        fig, ax = subplots(figsize = (7, max(len(df_temp) * 0.55, 3)))
        y_pos = np.arange(len(df_temp))
        ax.hlines(y_pos, df_temp['lower'], df_temp['upper'], color = 'a1', lw = 2.5, alpha = 0.6)
        ax.scatter(df_temp['EffectSize'], y_pos, color = 'a1', s = 55)
        ax.axvline(0)
        ax.set_yticks(y_pos, df_temp['Study'])
        ax.invert_yaxis()
        ax.set_xlabel('Effect size')
        if title is not None:
            ax.set_title(title)
        fig.save(filepath)
    return res if full_output else (combined_effect_size, p_value)


def get_glycan_change_over_time(
        data: np.ndarray,  # 2D array with columns [timepoint, abundance]
        degree: int = 1,  # Polynomial degree for regression
        scale_var: float = 0,  # Scale uncertainty of a sample's log-ratio, added to the residual variance
        n_covariates: int = 0  # Residual degrees of freedom already taken by covariates removed from both columns
) -> tuple[float | np.ndarray, float]:  # (regression coefficients, t-test/F-test p-value)
    "Fits polynomial regression (default: linear) to glycan abundance time series data using OLS, testing significance of temporal changes"
    # Extract arrays for time and glycan abundance from the 2D input array
    time, glycan_abundance = data[:, 0], data[:, 1]
    if degree == 1:
        ssx, ssxy, _, ssy = np.cov(time, glycan_abundance, bias = 1).flat
        coefficients, dfr = ssxy / ssx, len(time) - 2 - n_covariates
        r = np.clip(ssxy / np.sqrt(ssx * ssy), -1, 1) if ssx * ssy else 0.0
        p_value = 1.0
        if dfr > 0:
            p_value = 2 * stdtr(dfr, -abs(r * np.sqrt(dfr / ((1 - r + 1e-20) * (1 + r + 1e-20)))))
            if scale_var:
                p_value = 2 * stdtr(dfr, -abs(coefficients) / np.sqrt((1 - r ** 2) * ssy / ssx / dfr + scale_var / np.sum((time - time.mean()) ** 2)))
    else:
        # Polynomial Regression
        if len(np.unique(time)) <= degree:  # too few timepoints for a curve of this degree
            return np.full(degree + 1, np.nan), 1.0
        coefficients = np.polyfit(time, glycan_abundance, degree)
        residuals = glycan_abundance - np.polyval(coefficients, time)
        n = len(time)
        ss_res, ss_tot = float(np.sum(residuals ** 2)), float(np.sum((glycan_abundance - glycan_abundance.mean()) ** 2))
        df_resid = n - degree - 1 - n_covariates
        p_value = 1.0 if (df_resid < 1 or ss_res <= 0 or ss_tot <= ss_res) else float(
            fdtrc(degree, df_resid, ((ss_tot - ss_res) / degree) / (ss_res / df_resid + scale_var)))
    return coefficients, p_value


def get_time_series(
        df: pd.DataFrame | str | Path,  # DataFrame with sample IDs as 'sampleID_timepoint_replicate' in col 1 (e.g., T1_h5_r1); with several sampleIDs, a linear trend compares each one followed over time with itself and counts replicates as one sample
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known', 'exhaustive'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        degree: int = 1,  # Polynomial degree for regression
        min_samples: float = 0.1,  # Min fraction (0-1) of non-zero samples required
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"; None auto-decides
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, added to the variance of the test
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        glycoproteomics: bool | None = None, # Whether rows are glycoforms, ordered by composition containment instead of substructure containment; default: whenever every row label is protein_site_glycan
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        covariates: pd.DataFrame | pd.Series | dict | None = None,  # per-sample nuisance variables indexed by sample column name (e.g., disease status, sex, batch), fit beside the timepoint, so a trend is the one given them; linear trends (degree = 1) only
        metadata: pd.DataFrame | None = None,  # per-sample variables indexed by sample column name, for formula; default: the frame's metadata (a GlycoDataFrame brings its own), with 'time', 'subject' (the sampleID), and 'sample' (the sampleID at a timepoint) read from 'sampleID_timepoint_replicate' names where it has none
        formula: str | None = None,  # R-style formula over metadata's columns, such as '~ day * group + batch' or, for subjects followed over time, '~ day * group + (1 | subject)': every sample metadata describes is fit, and numeric variables are slopes; replaces covariates and degree
        test: str | tuple | list | None = None  # with formula, what to test: a term ('day:group', for trends that differ between groups), a (variable, level, reference) comparison, or an expression over cells; default: the highest-order term with a numeric variable
) -> GlycoDataFrame:  # DataFrame with regression coefficients and FDR-corrected p-values
    "Analyzes time series glycomics data, or abundance against any continuous variable such as age or dose, using polynomial regression, optionally adjusted for covariates; with a formula, tests any term of a linear model of the samples' metadata, such as whether trends differ between groups"
    if formula is not None and (covariates is not None or degree != 1):
        raise ValueError("formula replaces covariates and degree: name covariates as terms of the formula, which fits a linear trend per numeric variable.")
    if covariates is not None and degree != 1:
        raise ValueError("covariates take a linear trend (degree = 1): a polynomial would need each of its terms adjusted.")
    if isinstance(df, (str, Path)):
        df = read_abundances(df)
    if formula is not None and metadata is None:
        metadata = df.metadata if isinstance(df, GlycoDataFrame) else pd.DataFrame()
    if glycoproteomics is None:  # decided on the labels, which survive pd.DataFrame(), to_csv, and a reader; attrs did not, and outlived a collapse to compositions
        labels = df.iloc[:, 0] if isinstance(df.iloc[0, 0], str) else df.index
        glycoproteomics = len(labels) > 0 and all(GLYCOFORM_ID.fullmatch(str(k)) for k in labels)
    df = df.fillna(0)
    if isinstance(df.iloc[0, 0], str):
        df = df.set_index(df.columns[0])
    col_is_sample, row_is_sample = [len(p) > 1 and p[1][1:].replace('.', '', 1).isdigit() for p in (str(df.columns[0]).split('_'), str(df.index[0]).split('_'))]
    if not glycoproteomics and row_is_sample and not col_is_sample:
        df = df.T  # samples as rows are recognized by their sampleID_timepoint name; testing glycans for a linkage dash transposed compositions (Hex5HexNAc4), and glycoform IDs fit the sample pattern, so they never transpose
    samples, named = df.columns.tolist(), {}
    for x in df.columns:
        try:
            named[x] = float(str(x).split('_')[1].strip('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'))  # units before or after the timepoint (h5, 5h, d0) are dropped, a bare number (63) is read whole
        except (IndexError, ValueError):
            continue
    course = pd.DataFrame({'time': list(named.values()), 'subject': [str(x).split('_')[0] for x in named]}, index = list(named))
    course['sample'] = [f'{s}_{t:g}' for s, t in zip(course['subject'], course['time'])]  # what the replicates of a sampleID at a timepoint have in common
    if formula is None:
        if len(named) < len(samples):
            raise ValueError(f"Sample columns have to be named 'sampleID_timepoint_replicate' (e.g., 'T1_h5_r1'); could not read a timepoint from {[x for x in samples if x not in named][:3]}")
        time = np.array([named[x] for x in samples])
        if degree == 1:  # the timepoint as a numeric variable of the same linear model a formula runs through
            times = course.groupby('subject')['time'].nunique()
            repeats = len(times) > 1 and len(course) > course['sample'].nunique() > 2  # with a single sampleID, nothing tells technical replicates from samples of their own, and two samples leave no variance between them to test against
            design, hypothesis, _ = _group_design(samples, None, 'time', subjects = course['subject'].tolist() if len(times) > 1 and times.min() > 1 and covariates is None else None, covariates = covariates, time = time,
                                                   random = not repeats and len(times) > 2, replicates = course['sample'].tolist() if repeats else None)
    else:
        metadata, (terms, _, random) = metadata.copy(), _parse_formula(formula)
        unread = [v for v in course.columns if v not in metadata.columns and (v == random or any(v in tm for tm in terms))]
        if unread and named:  # the time, subject, and sample of a formula, where metadata has none, are read from 'sampleID_timepoint_replicate' names, as the call without formula reads them
            metadata = metadata if metadata.index.isin(samples).any() else pd.DataFrame(index = list(named))  # samples as rows bring no metadata of their own
            metadata[unread] = course[unread].reindex(metadata.index)
        samples = [c for c in df.columns if c in metadata.index]
        if not samples:
            raise ValueError("formula needs metadata: per-sample variables indexed by the sample column names (a GlycoDataFrame brings its own), and none of the samples has any.")
        df = df[samples]
        design = _design_matrix(metadata, formula, samples = samples)
        if test is None:
            numeric = [tm for tm in design['terms'] if any(v not in design['levels'] for v in tm)]
            if not numeric:
                raise ValueError(f"'{formula}' has no numeric variable whose trend could be tested; name a term with test, or compare groups with get_glycanova(formula = ...).")
            test = ':'.join(max(numeric, key = len))
        hypothesis = _hypothesis(design, test)
    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(_layout(design, hypothesis)['n'] if degree == 1 else len(samples))
    # over all samples as one group: within groups, a glycan one group never detected would get a floor, an extreme log-ratio no trend test can absorb
    df, df_org, _, _ = preprocess_data(df.reset_index(names = 'glycan'), group1 = [1] * len(samples), group2 = [], experiment = "anova", motifs = motifs, glycoproteomics = glycoproteomics, feature_set = feature_set, impute = impute,
                                       min_samples = min_samples, transform = transform, gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs, random_state = random_state, motif_dag = motifs or grouped_BH)
    df, dag, sv = df.drop(index = df_org.attrs['constant'], errors = 'ignore'), df_org.attrs.get('motif_dag'), df_org.attrs['scale_var']
    if degree == 1 or formula is not None:  # one linear model for every feature: the trend's t test (its scale uncertainty over the spread of the timepoints), or the F test of a term of several df
        fit, neighbors = _linear_fit(df[samples].to_numpy(dtype = float), design, hypothesis = hypothesis), dag_neighbors(df.index.tolist(), dag)
        rows = len(np.atleast_2d(hypothesis[1]))
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            s2 = fit['ssr'] / fit['dfr']
            pvals = _moderated_test(s2, fit['dfr'], est = fit['est'][:, 0], var = fit['var'], neighbors = neighbors, scale_var = sv)[0] if rows == 1 else \
                _moderated_test(s2, fit['dfr'], ssh = fit['ssh'], q = fit['q'], neighbors = neighbors, scale_var = sv)[0]
        change = fit['est'][:, 0] if rows == 1 else list(fit['est'])
        df_out = GlycoDataFrame({'Glycan': df.index, 'Change': change, 'p-val': np.where(np.isfinite(pvals), pvals, 1.0)})  # a feature without residual df, or without any variance, shows no trend
    else:
        Y = df[samples].to_numpy(dtype = float)
        df_out = GlycoDataFrame([(c, *get_glycan_change_over_time(np.column_stack((time, y))[np.isfinite(y)], degree = degree, scale_var = sv)) for c, y in zip(df.index, Y)],
                                columns = ['Glycan', 'Change', 'p-val'])
    if grouped_BH and dag is not None:
        corrpvals, significance = _family_corrected(df_out['Glycan'].tolist(), df_out['p-val'].tolist(), alpha, dag)
    else:
        corrpvals, significance = correct_multiple_testing(df_out['p-val'], alpha)
    df_out['corr p-val'] = corrpvals
    df_out['significant'] = significance
    df_out.attrs.update(
        {'alpha': alpha, 'n': len(samples), 'test': f'moderated test of {hypothesis[2]}' if formula is not None else 'moderated trend given covariates' if covariates is not None else 'moderated trend' if degree == 1 else 'polynomial trend', 'transform': df_org.attrs['transform'], 'paired': False})
    return df_out.sort_values(by = 'corr p-val')


def _family_corrected(names: list[str], # features
                      pvals: list[float], # their p-values
                      alpha: float, # significance threshold
                      dag: nx.DiGraph # containment DAG, whose rarest root ancestors are the families
                      ) -> tuple[list[float], list[bool]]: # (corrected p-values, never below the raw ones; significance)
    "Two-stage Benjamini-Hochberg within the motif families of a containment DAG"
    grouped_glycans, grouped_pvals = select_grouping(pd.DataFrame(), pd.DataFrame(), names, pvals, grouped_BH = True, dag = dag)  # the DAG branch reads only names and p-values
    corrpvals, significance_dict = TST_grouped_benjamini_hochberg(grouped_glycans, grouped_pvals, alpha)
    return [max(corrpvals[g], p) for g, p in zip(names, pvals)], [significance_dict[g] for g in names]


@_abundance_input('df_in')
def get_jtk(
        df_in: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (first column), then groups arranged by ascending timepoints
        timepoints: int,  # Number of timepoints (each must have same number of replicates)
        interval: int,  # Time units between experimental timepoints
        periods: int | list[int] = [12, 24],  # Cycle length(s) to test, in the time units of interval (e.g., hours)
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known', 'exhaustive', 'terminal'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"; None auto-decides
        gamma: float = 0.07,  # Unused, since a rank test has no variance to carry it; kept so existing calls keep working
        correction_method: str = "two-stage",  # Multiple testing correction method
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        glycoproteomics: bool | None = None,  # Whether rows are glycoforms, ordered by composition containment instead of substructure containment; default: whenever every row label is protein_site_glycan
        random_state: int | np.random.Generator | None = None  # optional random state for reproducibility
) -> GlycoDataFrame:  # DataFrame with JTK results: adjusted p-values, period length, lag phase, amplitude
    "Identifies rhythmically expressed glycans using Jonckheere-Terpstra-Kendall algorithm for time series analysis"
    n = df_in.shape[1] - 1
    if n % timepoints:
        raise ValueError(
            f"{n} sample columns cannot be split into {timepoints} timepoints with the same number of replicates each; check timepoints and that the first column holds the glycans.")
    alpha = get_alphaN(n)
    jtk = JTKTest(timepoints, periods, interval, n // timepoints)
    df, df_org, _, _ = preprocess_data(df_in, group1 = [1] * n, group2 = [], experiment = "anova", motifs = motifs, glycoproteomics = glycoproteomics, feature_set = feature_set, custom_motifs = custom_motifs,
                                       transform = transform, random_state = random_state, circadian = True, motif_dag = motifs or grouped_BH)
    df = df.drop(index = df_org.attrs['constant'], errors = 'ignore')
    if len(df) and df.isna().any(axis = 1).all():
        raise ValueError("Every glycosite is unmeasured in at least one sample, and the ranks of get_jtk need all of them; get_cosinor tests each glycosite on the samples that measured it.")
    df = df.dropna()  # ranks need every sample, so the glycoforms of a site missing in one are not tested
    dag = df_org.attrs.get('motif_dag')
    results = []
    for name, values in zip(df.index, df.to_numpy(dtype = float)):
        p_val, period, phase, tau = jtk.test(values)
        results.append([name, p_val, period, phase, abs(tau)])
    df_out = GlycoDataFrame(results,
                            columns = ['Molecule_Name', 'Adjusted_P_value', 'Period_Length', 'Lag_Phase', 'Amplitude'])
    if grouped_BH and dag is not None:
        corrpvals, significance = _family_corrected(df_out['Molecule_Name'].tolist(), df_out['Adjusted_P_value'].tolist(), alpha, dag)
    else:
        corrpvals, significance = correct_multiple_testing(df_out.iloc[:, 1].tolist(), alpha,
                                                           correction_method = correction_method)
    df_out['Adjusted_P_value'] = corrpvals
    df_out['significant'] = significance
    df_out.attrs.update({'alpha': alpha, 'n': n, 'test': 'JTK_CYCLE', 'transform': df_org.attrs['transform'], 'paired': False})
    return df_out.sort_values("Adjusted_P_value").reset_index(drop = True)


@_abundance_input('df_in')
def get_cosinor(
        df_in: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (first column) and samples in the other columns
        timepoints: int | str | list[float] | np.ndarray,  # Number of timepoints, for columns arranged by ascending time with equal replicates (as in get_jtk), the time of each sample column (any spacing or replication), or the metadata column that holds it
        interval: float = 1,  # Time units between timepoints (only used if timepoints is a number)
        periods: float | list[float] = [24],  # Candidate period(s) in time units; each feature gets its best-fitting one, with the p-value Bonferroni-corrected for the number of candidates
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['known', 'exhaustive', 'terminal'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"; None auto-decides
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, added to the variance of the test
        correction_method: str = "two-stage",  # Multiple testing correction method
        grouped_BH: bool = False,  # Two-stage adaptive Benjamini-Hochberg within groups instead of over all features: DAG-grouped families for motifs and glycoforms; at equal false positives this does worse than a flat correction, so it is only on request
        glycoproteomics: bool | None = None,  # Whether rows are glycoforms, whose rhythm is then tested within their glycosite; default: whenever every row label is protein_site_glycan
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        metadata: pd.DataFrame | None = None,  # per-sample variables indexed by sample column name, for formula; default: the frame's metadata
        formula: str | None = None,  # R-style formula over metadata's columns and rhythm, the cosine and sine of the period, such as '~ rhythm * diet' or '~ rhythm + batch': every sample metadata describes is fit
        test: str | None = None  # with formula, the term with rhythm to test ('rhythm:diet', for rhythms that differ between diets); default: the highest-order one
) -> GlycoDataFrame:  # DataFrame with cosinor results: best period, mesor, amplitude, acrophase (peak time, on the time axis of timepoints; for an interaction, all three per group), R2, raw and adjusted p-values
    "Identifies rhythmically expressed glycans or motifs with single-harmonic cosinor regression over all samples, reporting amplitude and acrophase (peak time) next to an F-test against no rhythm that accounts for batch effects of whole timepoints; unlike get_jtk, timepoints may be unevenly spaced or unevenly replicated. With a formula, tests any term with rhythm of a linear model of the samples' metadata, such as whether rhythms differ between groups"
    periods = [periods] if isinstance(periods, (int, float, np.number)) else list(periods)
    if not periods or min(periods) <= 0:
        raise ValueError(f"periods have to be positive cycle lengths in time units, got {periods}.")
    samples = df_in.columns[1:].tolist()
    n = len(samples)
    if metadata is None and isinstance(df_in, GlycoDataFrame):
        metadata = df_in.metadata
    if isinstance(timepoints, str):
        if metadata is None or timepoints not in metadata.columns:
            raise ValueError(f"metadata has no column '{timepoints}' with the time of each sample.")
        t = metadata[timepoints].reindex(samples).to_numpy(dtype = float)
    elif isinstance(timepoints, (int, np.integer)):
        if n % timepoints:
            raise ValueError(
                f"{n} sample columns cannot be split into {timepoints} timepoints with the same number of replicates each; check timepoints and that the first column holds the glycans, or pass the time of each sample column.")
        t = np.repeat(np.arange(timepoints) * interval, n // timepoints).astype(float)
    else:
        t = np.asarray(timepoints, dtype = float)
        if len(t) != n:
            raise ValueError(
                f"{len(t)} timepoints were given for {n} sample columns; pass one time per sample column, in column order.")
    meta, asked = pd.DataFrame(index = samples), [re.sub(r"^C\((.+)\)$", r"\1", x.strip()).strip('`') for x in (test or 'rhythm').split(':')]
    if formula is not None:
        meta = metadata.loc[[s for s in samples if s in metadata.index]].copy() if metadata is not None else meta.iloc[:0]
        if not len(meta):
            raise ValueError("formula needs metadata: per-sample variables indexed by the sample column names (a GlycoDataFrame brings its own), and none of the samples has any.")
        if not re.search(r'\brhythm\b', formula) or 'rhythm' not in asked:
            raise ValueError("Name the rhythm as rhythm in formula and in test, as in formula = '~ rhythm * group' and test = 'rhythm:group'.")
        t = pd.Series(t, index = samples).loc[meta.index].to_numpy()
    samples, n = meta.index.tolist(), len(meta)
    if np.isnan(t).any() or len(np.unique(t)) < 4:
        raise ValueError(
            f"A cosinor needs a time for every sample and at least 4 distinct timepoints to test for a rhythm, got {len(np.unique(t[np.isfinite(t)]))}.")
    alpha = get_alphaN(n)
    df, df_org, _, _ = preprocess_data(df_in if formula is None else df_in[[df_in.columns[0]] + samples], group1 = [1] * n, group2 = [], experiment = "anova", motifs = motifs, glycoproteomics = glycoproteomics, feature_set = feature_set, custom_motifs = custom_motifs,
                                       transform = transform, gamma = gamma, random_state = random_state, circadian = True, motif_dag = motifs or grouped_BH)
    df = df.drop(index = df_org.attrs['constant'], errors = 'ignore')
    Y, dag, fits, correlation = df.to_numpy(dtype = float), df_org.attrs.get('motif_dag'), [], {}
    for period in periods:
        waves = {'cos_': np.cos(2 * np.pi * t / period).round(12), 'sin_': np.sin(2 * np.pi * t / period).round(12)}
        X = np.column_stack([np.ones(n), *waves.values()])
        waves = {k: v for j, (k, v) in enumerate(waves.items(), 1) if np.linalg.matrix_rank(X[:, :j + 1]) > np.linalg.matrix_rank(X[:, :j])}  # one of them is all that timepoints half a period apart resolve, and none where all fall on one phase
        if not waves:
            continue
        design = _design_matrix(meta.assign(**waves), re.sub(r'\brhythm\b', f"({' + '.join(waves)})", formula or '~ rhythm'), samples = samples)
        if design['random'] is not None:
            raise ValueError(f"get_cosinor compares rhythms within subjects, so name '{design['random']}' as a term of the formula, as in '~ {design['random']} + rhythm', instead of (1 | {design['random']}).")
        rhythmic = {tm: frozenset(tm) - set(waves) for tm in design['terms'] if set(tm) & set(waves)}
        others = sorted(set(asked) - {'rhythm'} if test else max(rhythmic.values(), key = len))
        tested = [tm for tm, rest in rhythmic.items() if rest == set(others)]
        if not tested:
            raise ValueError(f"'{test}' is not a term of '{formula}'.")
        cols = [0] + [c for tm in design['terms'] if tm in tested or not any(set(h) <= set(tm) for h in tested) for c in design['term_columns'][tm]]  # as _hypothesis: against the model of every term that does not contain it
        hypothesis = (cols, np.eye(len(cols))[[cols.index(c) for tm in tested for c in design['term_columns'][tm]]], 'rhythm')
        # a batch effect of a whole timepoint moves its replicates together, so the replicates are no independent evidence of a rhythm: they correlate by what the timepoints vary beyond the model
        by = [v for v in design['levels'] if any(v in rest for rest in rhythmic.values())]
        blocks = pd.factorize(pd.Series(list(zip(t, *(design['data'][v].astype(str) for v in by)))))[0]
        rho = correlation[period] = _block_correlation(Y, design['X'], blocks)
        fit = _linear_fit(Y, design, hypothesis = hypothesis, blocks = blocks, rho = rho)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            p = _moderated_test(fit['ssr'] / fit['dfr'], fit['dfr'], ssh = fit['ssh'], q = fit['q'], moderate = False, scale_var = df_org.attrs['scale_var'])[0]
            r2 = fit['ssh'] / (fit['ssh'] + fit['ssr'])
        # mesor, cosine, and sine of every group whose rhythms are compared, or of all samples
        cells = list(iter_product(*(design['levels'].get(v, [None]) for v in others)))
        k = len(waves) + 1
        rows = np.vstack([_encode(design, {**{v: [x] * k for v, x in zip(others, cell)}, **{w: np.eye(k)[j] for j, w in enumerate(waves, 1)}})[0][:, design['kept']] for cell in cells])
        coef = dict(zip(['mesor', *waves], np.moveaxis(_linear_fit(Y, design, hypothesis = (list(range(rows.shape[1])), rows, ''), blocks = blocks, rho = rho)['est'].reshape(len(Y), len(cells), k), 2, 0)))
        mesor, (cosine, sine) = coef['mesor'], [coef[w] - coef['mesor'] if w in waves else np.zeros((len(Y), len(cells))) for w in ('cos_', 'sin_')]
        names = [''] if len(cells) == 1 else ['_' + ':'.join(cell) for cell in cells]
        fits.append(pd.DataFrame({'P_value': np.where(np.isfinite(p), p, 1.0), 'Period_Length': period, **{f'Mesor{x}': mesor[:, i] for i, x in enumerate(names)}, **{f'Amplitude{x}': np.hypot(cosine, sine)[:, i] for i, x in enumerate(names)},
                                  **{f'Acrophase{x}': ((np.arctan2(sine, cosine) * period / (2 * np.pi)) % period)[:, i] for i, x in enumerate(names)}, 'R2': r2}, index = df.index))
    if not fits:
        raise ValueError(f"All samples fall on one phase of periods {periods}, so no rhythm of that length can be told from a constant level.")
    best = np.argmin([f['P_value'] for f in fits], axis = 0)
    df_out = pd.concat(fits).iloc[best * len(df) + np.arange(len(df))]
    df_out['P_value'] = np.minimum(df_out['P_value'] * len(fits), 1.0)
    df_out = GlycoDataFrame(df_out.rename_axis('Molecule_Name').reset_index())
    if grouped_BH and dag is not None:
        corrpvals, significance = _family_corrected(df_out['Molecule_Name'].tolist(), df_out['P_value'].tolist(), alpha, dag)
    else:
        corrpvals, significance = correct_multiple_testing(df_out['P_value'].tolist(), alpha,
                                                           correction_method = correction_method)
    df_out['Adjusted_P_value'] = corrpvals
    df_out['significant'] = significance
    df_out.attrs.update({'alpha': alpha, 'n': n, 'test': 'cosinor' if formula is None else f"cosinor test of {':'.join(['rhythm', *others])}", 'transform': df_org.attrs['transform'], 'paired': False, 'timepoint_correlation': correlation})
    return df_out.sort_values("Adjusted_P_value").reset_index(drop = True)


def _diversity_pval(
        a: np.ndarray,  # diversity index in group 1
        b: np.ndarray,  # diversity index in group 2, same order as a if paired
        paired: bool  # whether samples are paired
) -> float:  # two-sided p-value
    "Two-sided t-test p-value of b against a; when each group (paired: the difference) has zero variance, the t statistic is 0/0 or infinite, so this returns 1 for no difference and otherwise the exact rank-test p-value of complete separation (Wilcoxon signed-rank or Mann-Whitney)"
    if paired:
        d = b - a
        if np.ptp(d) == 0:
            return 1.0 if d[0] == 0 else min(1.0, 2 / 2 ** len(d))
        return _ttest_pvalue(b, a, paired = True)
    if np.ptp(a) == 0 and np.ptp(b) == 0:
        return 1.0 if a[0] == b[0] else 2 / comb(len(a) + len(b), len(a))
    return _ttest_pvalue(b, a)


@_abundance_input('df')
def get_biodiversity(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1), abundances in columns
        group1: list[str | int] | None = None,  # First group column indices or group labels; default: from the frame's contrasts
        group2: list[str | int] | None = None,  # Second group indices or additional group labels; default: from the frame's contrasts
        metrics: list[str] = ['alpha', 'beta'],  # Diversity metrics to calculate
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ['exhaustive', 'known'],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        paired: bool | None = None,  # Whether samples are paired; each pair then has a random intercept, as with formula = '~ group + (1 | subject)'; default: from the frame
        permutations: int = 999,  # Number of permutations for ANOSIM/PERMANOVA; paired samples are swapped within pairs (ANOSIM) or keep their pairs in the model (PERMANOVA)
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"
        dist_func: str | Callable | None = None,  # scipy.spatial.distance metric name or callable for beta diversity; default: braycurtis if transform = "Nothing", else euclidean (Aitchison distance on log-ratios)
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio; these tests take no such variance, so it has no effect here
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        circadian: bool = False,  # test whether diversity changes rhythmically over time via JTK
        timepoints: int | None = None,  # number of timepoints, columns ordered by ascending timepoint (required if circadian)
        interval: int = 1,  # time units between timepoints (only relevant if circadian)
        periods: int | list[int] = [12, 24],  # cycle length(s) to test (only relevant if circadian)
        glycoproteomics: bool | None = None,  # Whether rows are glycoforms (protein_site_glycan): alpha diversity becomes each glycosite's microheterogeneity (rows protein_site_metric) and beta diversity the Aitchison distance over glycosites; default: whenever every row label is protein_site_glycan
        formula: str | None = None,  # an R-style model of the samples' metadata, instead of group1 and group2 (e.g., '~ treatment + batch', '~ genotype * treatment', '~ age + sex', '~ subject + timepoint', or '~ group * timepoint + (1 | subject)'): every sample that metadata describes is fit, each diversity index by a linear model and beta diversity by a PERMANOVA of the same design
        test: Any = None,  # with formula, what to test: a term (a factor, a numeric variable, or an interaction), a (variable, level, reference level) comparison, or an expression over cells; default: the first term (beside a factor that pairs samples)
        metadata: pd.DataFrame | None = None  # with formula, the per-sample variables, indexed by sample name; default: the frame's metadata
) -> tuple:  # First DataFrame with diversity indices and test statistics, second with beta-diversity distance matrix
    "Calculates alpha (Shannon/Simpson) and beta (ANOSIM/PERMANOVA) diversity measures from glycomics data, or per-glycosite microheterogeneity from glycoproteomics data; compared between groups, over a rhythm, or for any term or comparison of a formula"
    random_state = 0 if random_state is None else random_state
    raw, gcol, design = df, GlycoDataFrame(df)._glycan_col or df.columns[0], None
    if formula is not None:
        if group1 or group2 or paired or circadian:
            raise ValueError("formula describes the samples by their metadata, so it replaces group1, group2, paired, and circadian; leave those out.")
        design, hypothesis, layout, test, samples, group1, group2, paired = _formula_setup(df, metadata, formula, test, False)
        df = df if group2 else df[[gcol] + samples]
        if _cells_alone(design, hypothesis, layout, paired):  # groups (or pairs) and nothing else, which the tests of groups compare without assuming equal variances
            design = None
    elif group1 is None and isinstance(df, GlycoDataFrame) and df._contrasts:
        group1, group2 = list(df.group1), list(df.group2)
    paired = df.paired if paired is None and isinstance(df, GlycoDataFrame) else bool(paired)
    experiment = "diff" if group2 else "anova"
    if circadian and not timepoints:
        raise ValueError("circadian = True needs timepoints: pass the number of timepoints your columns are ordered by (e.g., timepoints = 6 for 6 timepoints x replicates), so that replicates per timepoint can be derived.")
    periods = [periods] if isinstance(periods, (int, float, np.number)) else list(periods)
    if paired and group2 and len(group1) != len(group2):
        raise ValueError(
            f"For paired samples, group1 and group2 have to be the same size; got {len(group1)} and {len(group2)}.")
    df, df_org, group1, group2 = preprocess_data(df, group1 = group1, group2 = group2, experiment = experiment, motifs = motifs,
                                                 impute = False, transform = transform, feature_set = feature_set, paired = paired,
                                                 gamma = gamma, custom_scale = custom_scale, custom_motifs = custom_motifs,
                                                 random_state = random_state, glycoproteomics = glycoproteomics,
                                                 motif_dag = False)  # rows are diversity metrics, not motifs, so a containment DAG has nothing to group here
    shopping_cart = []
    distance_matrix = pd.DataFrame()
    model = None if design is None else (design, hypothesis, layout)  # the linear model that tests alpha diversity
    group_sizes = group1 if not group2 else len(group1) * [1] + len(group2) * [2]
    group_counts = Counter(group_sizes)
    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(len(group_sizes) if formula is None else layout['n'])
    if 'alpha' in metrics:
        # impute = False still floors a glycan that is zero in a whole group (for the log-ratios), so richness counts what the input measured; it counted every floored glycan or motif as present
        raw = raw[[gcol] + df_org.columns.tolist()].fillna(0)
        measured = (quantify_motifs(raw, feature_set = feature_set, custom_motifs = custom_motifs, remove_redundant = False) if motifs else raw.set_index(gcol).groupby(level = 0).sum()).gt(0).reindex(df_org.index, fill_value = False)
    if 'alpha' in metrics and glycoproteomics:
        # Glycoforms of different glycosites never compete, so whole-sample diversity over glycopeptides mixes protein abundance and coverage into it; a site's diversity is computed on its within-site shares wherever it was measured, NaN elsewhere
        sites = pd.Series([split_glycoform_id(k)[0] for k in df_org.index], index = df_org.index)
        a_df = pd.DataFrame({f'{site}_{name}': [np.nan if np.isnan(v).all() else fn(np.nan_to_num(v) * (m if name == 'species_richness' else 1)) for v, m in zip(g.to_numpy(dtype = float).T, measured.loc[g.index].to_numpy().T)]
                             for site, g in df_org.groupby(sites, sort = False) for name, fn in (('species_richness', sequence_richness), ('shannon_diversity', shannon_diversity_index),
                                                                                                   ('simpson_diversity', simpson_diversity_index))}, index = df_org.columns).T
        if circadian:
            jtk = JTKTest(timepoints, periods, interval, df_org.shape[1] // timepoints)
            for metric, row in a_df[a_df.notna().all(axis = 1)].iterrows():  # JTK needs every timepoint replicate
                p_val, period, phase, tau = jtk.test(row.to_numpy(dtype = float))
                shopping_cart.append(pd.DataFrame({'Metric': f'{metric} (JTK)', 'p-val': p_val, 'Period length': period, 'Lag phase': phase, 'Amplitude': abs(tau)}, index = [0]))
        elif design is None and (group2 or len(group_counts) > 2):
            test = ('group', '2', '1') if group2 else 'group'
            model = _group_design(list(range(len(group_sizes))), group_sizes, test, subjects = list(range(len(group1))) * 2 if group2 and paired else None, random = True)
    elif 'alpha' in metrics:
        per_sample = np.ascontiguousarray(df_org.to_numpy(dtype = float).T)  # one contiguous row per sample, so each index sees exactly the column DataFrame.apply handed it, minus a Series construction per sample
        unique_counts = pd.Series([sequence_richness(v) for v in np.ascontiguousarray(df_org.where(measured, 0).to_numpy(dtype = float).T)], index = df_org.columns)
        shan_div = pd.Series([shannon_diversity_index(v) for v in per_sample], index = df_org.columns)
        simp_div = pd.Series([simpson_diversity_index(v) for v in per_sample], index = df_org.columns)
        a_df = pd.DataFrame({'species_richness': unique_counts,
                             'shannon_diversity': shan_div, 'simpson_diversity': simp_div}).T
        if design is not None:
            pass  # tested by the model below
        elif circadian:
            jtk = JTKTest(timepoints, periods, interval, df_org.shape[1] // timepoints)
            for metric_name, series in (('Species richness', unique_counts), ('Shannon diversity', shan_div),
                                        ('Simpson diversity', simp_div)):
                p_val, period, phase, tau = jtk.test(series.values.astype(float))
                shopping_cart.append(pd.DataFrame(
                    {'Metric': f'{metric_name} (JTK)', 'p-val': p_val, 'Period length': period, 'Lag phase': phase,
                     'Amplitude': abs(tau)}, index = [0]))
        elif len(group_counts) == 2 and group2:
            df_a, df_b = a_df[group1], a_df[group2]
            mean_a, mean_b = [np.mean(row_a) for row_a in df_a.values], [np.mean(row_b) for row_b in df_b.values]
            pvals = []
            effect_sizes = []
            for row_a, row_b in zip(df_a.values, df_b.values):
                if row_a.shape == row_b.shape and np.allclose(row_a, row_b, rtol = 1e-5, atol = 1e-8):
                    pvals.append(1.0)
                    effect_sizes.append(0.0)
                else:
                    pval = _diversity_pval(row_a, row_b, paired)
                    pvals.append(float(np.clip(pval, np.nextafter(0, 1), 1.0)) if np.isfinite(pval) else 1.0)
                    effect, _ = cohen_d(row_b, row_a, paired = paired)
                    effect_sizes.append(effect)
            a_df_stats = pd.DataFrame(list(zip(a_df.index.tolist(), mean_a, mean_b, pvals, effect_sizes)),
                                      columns = ["Metric", "Group1 mean", "Group2 mean", "p-val", "Effect size"])
            shopping_cart.append(a_df_stats)
        elif all(count > 2 for count in group_counts.values()) and len(group_counts) > 2:
            sh_stats = alpha_biodiversity_stats(shan_div, group_sizes)
            shopping_cart.append(
                pd.DataFrame({'Metric': 'Shannon diversity (ANOVA)', 'p-val': sh_stats[1], 'Effect size': sh_stats[0]},
                             index = [0]))
            si_stats = alpha_biodiversity_stats(simp_div, group_sizes)
            shopping_cart.append(
                pd.DataFrame({'Metric': 'Simpson diversity (ANOVA)', 'p-val': si_stats[1], 'Effect size': si_stats[0]},
                             index = [0]))
    if 'alpha' in metrics and model is not None:
        groups, one, cells = design is None, len(np.atleast_2d(model[1][1])) == 1, model[2]
        Y = a_df.to_numpy(dtype = float) if groups else a_df[samples].to_numpy(dtype = float)
        if groups and group2 and paired:
            both = np.isfinite(Y) & np.isfinite(np.roll(Y, len(group1), axis = 1))
            Y = np.where(both.sum(axis = 1, keepdims = True) < 4, np.nan, Y)  # a site takes two complete pairs, and then every sample that measured it
        parts = [cells['code'] == c for c in np.flatnonzero(cells['involved'])] if cells['C'] is not None else list(np.eye(Y.shape[1], dtype = bool))
        who = np.arange(Y.shape[1]) if model[0]['random'] is None else model[0]['blocks']  # with a random effect, a subject counts once per group
        sides = []  # with a random effect, the samples of each compared level, taken from what differs between subjects if any tested variable does
        if model[0]['random'] is not None and cells['C'] is not None:
            tested, use = model[0]['data'][cells['tested']].astype(str), np.any(parts, axis = 0)
            level = pd.factorize(pd.MultiIndex.from_frame(tested[[v for v in tested if tested[v].groupby(who).nunique().max() == 1] or cells['tested']]))[0]
            sides = [use & (level == k) for k in np.unique(level[use])]
        for k in range(0 if one or not groups else 1, 3):  # richness (left out between more than two groups), Shannon, and Simpson, each with its variance moderated over all glycosites
            y = Y[k::3].copy()
            n = np.stack([(np.isfinite(y[:, c]) @ (who[c][:, None] == np.unique(who[c]))).sum(axis = 1) for c in parts], axis = 1)
            if glycoproteomics and cells['C'] is not None:
                y[(n == 1).any(axis = 1) | ((n > 1).sum(axis = 1) < min(len(parts), 3))] = np.nan  # a site measured in one sample of a group has no variance there to test against
            fit = _model_tests(y, *model, spec = test, moderate = glycoproteomics, t = one)
            pvals, change, exact = np.clip(fit['p'], np.nextafter(0, 1), 1.0), fit['est'][:, 0], fit['sd'] < 1e-6
            same = exact & (np.abs(fit['est']).max(axis = 1) <= 1e-6)  # e.g., a richness every sample shares
            # Complete separation without any variance gets the p-value of its rank test: signed-rank for pairs, else Mann-Whitney
            rank = 2.0 ** (1 - fit['n']) if fit['scale'] == 2 else np.array([min(1.0, (1 + one) * prod(factorial(x) for x in m) / factorial(sum(m))) for m in n.tolist()])
            if sides:  # subjects on one side trade places, those on several swap their own samples
                seen = np.stack([np.isfinite(y[:, c]) @ (who[c][:, None] == np.unique(who)) for c in sides], axis = 2)
                several = seen.sum(axis = 2)
                rank = np.array([min(1.0, (1 + one) * prod(factorial(x) for x in m) / factorial(sum(m)) / prod(factorial(x) for x in s)) for m, s in zip((seen & (several == 1)[..., None]).sum(axis = 1).tolist(), several.tolist())])
            if glycoproteomics:  # a glycosite that is constant in one group gets no smaller one, as nothing there shows its variance
                lo, hi = np.where(np.isfinite(y), y, np.inf), np.where(np.isfinite(y), y, -np.inf)
                constant = np.any([(hi[:, c].max(axis = 1) - lo[:, c].min(axis = 1) < 1e-3) & (n[:, i] > 1) for i, c in enumerate(parts)], axis = 0)  # traces of a second glycoform are no variance either
                pvals = np.where(constant, np.maximum(pvals, rank), pvals)
            pvals = np.where(same, 1.0, np.where(exact, rank, pvals))
            ok = np.isfinite(pvals)
            if not ok.any():
                continue
            if groups and group2:
                a, b = y[ok, :len(group1)], y[ok, len(group1):]
                size, effect_sizes = {'Group1 mean': np.nanmean(a, axis = 1), 'Group2 mean': np.nanmean(b, axis = 1)}, cohen_d(b, a, paired = paired)[0]
            else:
                with np.errstate(divide = 'ignore', invalid = 'ignore'):
                    effect_sizes = np.where(same, 0.0, np.where(exact, np.inf, 1.0) * (np.where(exact, np.sign(change), change / fit['sd']) if one else np.where(exact, 1.0, fit['stat'])))[ok]
                size = {'Difference': change[ok]} if one else {}
            shopping_cart.append(pd.DataFrame({'Metric': [m if one else f'{m} (ANOVA)' for m in a_df.index[k::3][ok]], **size, 'p-val': pvals[ok], 'Effect size': effect_sizes}))
    if 'beta' in metrics:
        if df.empty:
            raise ValueError("The table holds no measured value, so there is no composition to compute beta diversity on.")
        if not isinstance(df.index[0], str):
            df = df.set_index(df.columns[0])
        if glycoproteomics:
            df = df.dropna()  # within-site log-ratios exist only where a site was measured, so the distance runs over the glycoforms of sites seen in every sample
            if df.empty:  # pdist would return all zeros, which a permutation test then calls significant
                raise ValueError("No glycosite was measured in every sample, so there are no shared within-site log-ratios to compute beta diversity on; use metrics = ['alpha'] for per-glycosite microheterogeneity.")
        from scipy.spatial.distance import pdist, squareform
        distance_matrix = pd.DataFrame(squareform(pdist(df.values.T, metric = dist_func or (
            'braycurtis' if transform == "Nothing" else 'euclidean'))), index = df.columns, columns = df.columns)
        if circadian:
            n = distance_matrix.shape[0]
            tvec = np.repeat(np.arange(timepoints) * interval, n // timepoints)[:n].astype(float)
            J = np.eye(n) - np.ones((n, n)) / n
            G = -0.5 * J @ (distance_matrix.to_numpy() ** 2) @ J  # Gower-centered distances for db-RDA
            rng = np.random.default_rng(random_state) if not isinstance(random_state,
                                                                        np.random.Generator) else random_state
            for period in periods:
                w = 2 * np.pi / period
                X = np.column_stack([np.ones(n), np.cos(w * tvec), np.sin(w * tvec)])
                p = X.shape[1]
                pseudo_f = lambda design: (lambda H: np.trace(H @ G @ H) / (p - 1) / (
                            np.trace((np.eye(n) - H) @ G @ (np.eye(n) - H)) / (n - p)))(
                    design @ np.linalg.pinv(design.T @ design) @ design.T)
                f_obs = pseudo_f(X)
                perm_f = np.array([pseudo_f(X[rng.permutation(n)]) for _ in range(
                    permutations)])  # free permutation of cosinor design against fixed turnover structure
                p_val = (np.sum(perm_f >= f_obs) + 1) / (permutations + 1)
                shopping_cart.append(pd.DataFrame(
                    {'Metric': f'Beta diversity rhythm {period}h (db-RDA)', 'p-val': p_val, 'Period length': period,
                     'Effect size': f_obs}, index = [0]))
        elif design is not None:
            f, p = permanova_design(distance_matrix.loc[samples, samples], design, hypothesis, permutations = permutations, random_state = random_state)
            if np.isfinite(p):
                shopping_cart.append(pd.DataFrame({'Metric': 'Beta diversity (PERMANOVA)', 'p-val': p, 'Effect size': f}, index = [0]))
        elif all(count > 1 for count in group_counts.values()):
            pairs = list(range(len(group1))) * 2 if paired and group2 else None
            r, p = anosim(distance_matrix, group_labels_in = group_sizes, permutations = permutations,
                          random_state = random_state, pairs = pairs)
            b_test_stats = pd.DataFrame({'Metric': 'Beta diversity (ANOSIM)', 'p-val': p, 'Effect size': r},
                                        index = [0])
            shopping_cart.append(b_test_stats)
            f, p = permanova_with_permutation(distance_matrix, group_labels = group_sizes, permutations = permutations,
                                              random_state = random_state) if pairs is None else \
                permanova_design(distance_matrix, *_group_design(distance_matrix.columns.tolist(), group_sizes, 'group', subjects = pairs)[:2], permutations = permutations, random_state = random_state)
            b_test_stats = pd.DataFrame({'Metric': 'Beta diversity (PERMANOVA)', 'p-val': p, 'Effect size': f},
                                        index = [0])
            shopping_cart.append(b_test_stats)
    if not shopping_cart:
        raise ValueError(
            f"No diversity test could be run: metrics has to contain 'alpha' and/or 'beta' (got {metrics}), and each group needs at least two samples (three for alpha diversity across more than two groups).")
    df_out = pd.concat(shopping_cart, axis = 0).reset_index(drop = True)
    corrpvals, significance = correct_multiple_testing(df_out['p-val'], alpha)
    df_out["corr p-val"] = corrpvals
    df_out["significant"] = significance
    df_out.attrs.update(
        {'alpha': alpha, 'n': len(group_sizes), 'test': 'JTK_CYCLE per metric' if circadian else ('moderated ' if glycoproteomics else '') + ('ANOVA/t-test per metric' if design is None else f'linear model of {hypothesis[2]} per metric'), 'transform': df_org.attrs.get('transform'), 'paired': paired})
    return df_out.sort_values(by = ['corr p-val', 'p-val']).reset_index(drop = True), distance_matrix


@_abundance_input('df1', 'df2')
def get_SparCC(
        df1: pd.DataFrame | str | Path,  # First DataFrame with glycans in rows (col 1) and abundances in columns
        df2: pd.DataFrame | str | Path,  # Second DataFrame with same format as df1
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ["known", "exhaustive"],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"
        gamma: float = 0.07,  # Unused, since a rank correlation has no variance to carry it; kept so existing calls keep working
        partial_correlations: bool = False,  # Use regularized partial correlations
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        metadata: pd.DataFrame | None = None,  # per-sample variables indexed by the sample column names of df1, for formula; default: the metadata of df1, else of df2
        formula: str | None = None  # R-style formula over metadata's columns whose variables are taken out of both tables first, such as '~ group' for correlations within groups or '~ subject' for those within subjects; every sample metadata describes is used
) -> tuple[pd.DataFrame, pd.DataFrame]:  # (Spearman correlation matrix, FDR-corrected p-value matrix)
    "Calculates SparCC (Sparse Correlations for Compositional Data) between two matching datasets (e.g., glycomics), with a formula as partial correlations given the samples' variables"
    if formula is not None and metadata is None:
        metadata = next((d.metadata for d in (df1, df2) if isinstance(d, GlycoDataFrame) and d.metadata is not None), None)
    gcol2 = df1.columns[0] if df1.columns[0] in df2.columns else df2.columns[0]
    if set(df2.columns) - {gcol2} == set(df1.columns[1:]):  # the same samples are paired by name, in df1's order; a df2 with its glycans first but its samples in another order was paired by position
        df2 = df2[[gcol2] + df1.columns[1:].tolist()]
    if df1.shape[1] != df2.shape[1]:
        raise ValueError(
            f"df1 has {df1.shape[1] - 1} samples but df2 has {df2.shape[1] - 1}; SparCC correlates the two datasets sample by sample, so both need the same samples in the same order.")
    if formula is not None:
        if partial_correlations:
            raise ValueError("partial_correlations controls for other glycans or motifs, and formula for the samples' variables; use one of them.")
        kept = [0] + [i for i, s in enumerate(df1.columns) if i and metadata is not None and s in metadata.index]
        if len(kept) < 2:
            raise ValueError("formula needs metadata: per-sample variables indexed by the sample column names of df1 (a GlycoDataFrame brings its own), and none of the samples has any.")
        df1, df2 = df1.iloc[:, kept], df2.iloc[:, kept]
        design = _design_matrix(metadata, formula, samples = df1.columns[1:].tolist())
        if design['random'] is not None:
            raise ValueError(f"get_SparCC correlates within subjects, so name '{design['random']}' as a term of the formula, as in '~ {design['random']}', instead of (1 | {design['random']}).")
        if len(kept) - 1 <= design['X'].shape[1] + 1:
            raise ValueError(f"'{formula}' takes {design['X'].shape[1]} parameters, which leaves {len(kept) - 1} samples no degrees of freedom for a correlation.")
    df1, df2 = df1.copy(), df2.copy()
    df1.iloc[:, 0] = strip_suffixes(df1.iloc[:, 0])
    df2.iloc[:, 0] = strip_suffixes(df2.iloc[:, 0])
    # Drop rows with all zero, followed by outlier removal and imputation & normalization
    df1 = df1.loc[~(df1.iloc[:, 1:] == 0).all(axis = 1)]
    df1 = replace_outliers_winsorization(df1, relative = True)
    df1 = impute_and_normalize(df1, [df1.columns.tolist()[1:]], random_state = random_state)
    df2 = df2.loc[~(df2.iloc[:, 1:] == 0).all(axis = 1)]
    df2 = replace_outliers_winsorization(df2, relative = True)
    df2 = impute_and_normalize(df2, [df2.columns.tolist()[1:]], random_state = random_state)
    # Sample-size aware alpha via Bayesian-Adaptive Alpha Adjustment
    alpha = get_alphaN(df1.shape[1] - 1)
    if transform is None:
        transform = "ALR" if not motifs and _mostly_N(df1.iloc[:, 0]) and _mostly_N(df2.iloc[:, 0]) else "CLR"
    if transform not in ("ALR", "CLR", "Nothing"):
        raise ValueError("Only ALR and CLR are valid transforms for now.")
    # Quantify on raw abundances, then transform the motif composition, as preprocess_data/get_pca/get_time_series do; transforming glycans first centers motifs by the glycan geometric mean instead of the motif one
    if motifs:
        df1 = quantify_motifs(df1, feature_set = feature_set, custom_motifs = custom_motifs)
        df2 = quantify_motifs(df2, feature_set = feature_set, custom_motifs = custom_motifs) if '(' in df2.iloc[
            :, 0].values.tolist()[0] else df2.set_index(df2.columns.tolist()[0])
    else:
        df1 = df1.set_index(df1.columns.tolist()[0])
        df2 = df2.set_index(df2.columns.tolist()[0])
    if transform == "ALR":
        df1 = get_additive_logratio_transformation(df1.reset_index(), df1.columns.tolist(), [], paired = False,
                                                   gamma = 0, random_state = random_state)
        df1 = df1.set_index(df1.columns[0])
        df2 = get_additive_logratio_transformation(df2.reset_index(), df2.columns.tolist(), [], paired = False,
                                                   gamma = 0, random_state = random_state)
        df2 = df2.set_index(df2.columns[0])
    elif transform == "CLR":
        df1 = clr_transformation(df1 + 0.0000001, df1.columns.tolist(), [], gamma = 0, random_state = random_state)
        df2 = clr_transformation(df2 + 0.0000001, df2.columns.tolist(), [], gamma = 0, random_state = random_state)
    df1, df2 = df1.T, df2.T
    correlation_matrix = np.zeros((df1.shape[1], df2.shape[1]))
    p_value_matrix = np.zeros((df1.shape[1], df2.shape[1]))
    if partial_correlations:
        correlations_df1 = np.abs(np.corrcoef(df1.transpose()))
        correlations_df2 = np.abs(np.corrcoef(df2.transpose()))
        threshold = 0.5 if motifs else 0.2
    # Compute Spearman correlation for each pair of columns between transformed df1 and df2
    if partial_correlations:
        max_controls = min(df1.shape[0] // 5, 5)
        controls_i = [df1.values[
                          :, [k for k in range(df1.shape[1]) if correlations_df1[i, k] > threshold and k != i][
                              :max_controls]] for i in range(df1.shape[1])]
        controls_j = [df2.values[
                          :, [k for k in range(df2.shape[1]) if correlations_df2[j, k] > threshold and k != j][
                              :max_controls]] for j in range(df2.shape[1])]
        values1, values2 = df1.values, df2.values
        for i in range(df1.shape[1]):
            for j in range(df2.shape[1]):
                corr, p_val = partial_corr(values1[:, i], values2[:, j], np.hstack([controls_i[i], controls_j[j]]),
                                           motifs = motifs)
                correlation_matrix[i, j] = corr
                p_value_matrix[i, j] = p_val
    else:
        Q = np.linalg.qr(np.ones((len(df1), 1)) if formula is None else design['X'])[0]
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            Z1, Z2 = [np.where((norm := np.linalg.norm(E, axis = 0)) > 1e-9 * len(E), E / norm, np.nan) for E in (R - Q @ (Q.T @ R) for R in (np.column_stack([_average_ranks(c) for c in d.values.T]) for d in (df1, df2)))]
        correlation_matrix = np.clip(Z1.T @ Z2, -1, 1)
        p_value_matrix = _spearman_pvals(correlation_matrix, df1.shape[0], controls = Q.shape[1] - 1)
    p_value_matrix = np.reshape(correct_multiple_testing(p_value_matrix.flatten(), alpha)[0], p_value_matrix.shape)
    correlation_df = pd.DataFrame(correlation_matrix, index = df1.columns, columns = df2.columns)
    p_value_df = pd.DataFrame(p_value_matrix, index = df1.columns, columns = df2.columns)
    correlation_df.attrs.update(
        {'alpha': alpha, 'n': df1.shape[0], 'test': 'partial Spearman' if partial_correlations else 'Spearman' if formula is None else f"Spearman given '{formula}'",
         'transform': transform, 'paired': False})
    return correlation_df, p_value_df


def _plot_roc(fpr: np.ndarray,  # False positive rates
              tpr: np.ndarray,  # True positive rates
              roc_auc: float,  # Area under the curve
              title: str  # Plot title
              ) -> Any:  # viscose figure
    "Draws a ROC curve with its legend and the diagonal of chance"
    fig, ax = subplots()
    ax.plot([0, 1], [0, 1], color = 'muted', lw = 1.2, dash = (4, 3))
    ax.plot(fpr, tpr, color = 'a1', label = f'ROC Curve (area = {roc_auc:.2f})')
    ax.set(xlabel = 'False Positive Rate', ylabel = 'True Positive Rate', title = title)
    ax.legend('lower right')
    return fig


def multi_feature_scoring(
        df: pd.DataFrame,  # Transformed dataframe with glycans in rows, abundances in columns
        group1: list[str | int],  # First group indices/names
        group2: list[str | int],  # Second group indices/names
        filepath: str = '',  # Path to save ROC plot
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility; None means seed 0
        dag: nx.DiGraph | None = None,  # Motif containment DAG; collapses collinear parent/child motifs before selection
        title: str | None = None  # Plot title; None keeps the default, '' removes it
) -> tuple[LogisticModel, float, list[str]]:  # (logistic model of the selected features on all samples, ROC AUC of held-out samples, selected features)
    "Identifies minimal glycan feature set for group classification using L1-regularized logistic regression; the AUC and ROC curve come from samples held out of the feature selection and the fit, in five repeats of stratified 5-fold cross-validation (fewer folds when a group has fewer samples)"
    if group2:
        y = np.array([0] * len(group1) + [1] * len(group2))
    else:
        classes, y = np.unique(group1, return_inverse = True)
        if len(classes) != 2:
            raise ValueError(f"multi_score compares two groups, but {len(classes)} were given.")
    X = df.T.dropna(axis = 1)
    if dag is not None:
        # A parent motif and a child it always travels with are one signal; L1 would break that tie arbitrarily, so the more specific form is kept
        redundant = {p for p, c in dag.edges() if p in X.columns and c in X.columns
                     and abs(np.corrcoef(X[p].values, X[c].values)[0, 1]) > 0.99}
        X = X.drop(columns = list(redundant))
    columns, values = X.columns.tolist(), X.to_numpy(dtype = float)

    def select_and_fit(rows):
        for C in (1, 10, 100, 1000):  # on few samples the default penalty can zero every coefficient, which left nothing to fit below; it is relaxed until a feature survives
            kept = np.flatnonzero(np.abs(_logistic_fit(values[rows], y[rows], C = C, l1 = True)[0]) > 1e-5)
            if len(kept):
                break
        if dag is not None:
            # A parent is present wherever a selected child is, so keeping both puts one signal in the model twice
            picked = {columns[i] for i in kept}
            kept = np.array([i for i in kept if not (columns[i] in dag and nx.descendants(dag, columns[i]) & picked)], dtype = int)
        return kept, *_logistic_fit(values[rows][:, kept], y[rows])

    kept, coef, intercept = select_and_fit(np.ones(len(y), bool))
    model, selected_features = LogisticModel(coef, intercept), [columns[i] for i in kept]
    folds = min(5, np.bincount(y).min())
    if folds < 2:
        warnings.warn("A group of one sample leaves nothing to hold out, so there is no ROC AUC to report.")
        return model, np.nan, selected_features
    rng, labels, scores = np.random.default_rng(0 if random_state is None else random_state), [], []
    for _ in range(5):
        fold = np.empty(len(y), dtype = int)
        for c in (0, 1):
            members = rng.permutation(np.flatnonzero(y == c))
            fold[members] = rng.permutation(np.arange(len(members)) % folds)
        held_out = np.empty(len(y))
        for f in range(folds):
            kept, coef, intercept = select_and_fit(fold != f)
            held_out[fold == f] = values[fold == f][:, kept] @ coef + intercept
        labels.append(y)
        scores.append(held_out)
    roc_auc = float(np.mean([_roc_auc(a, b) for a, b in zip(labels, scores)]))
    # Plot ROC curve
    fpr, tpr = _roc_curve(np.concatenate(labels), np.concatenate(scores))
    finish(_plot_roc(fpr, tpr, roc_auc, 'ROC Curve with Optimal Features' if title is None else title), filepath = filepath)
    return model, roc_auc, selected_features


def get_roc(
        df: pd.DataFrame | str | Path,  # DataFrame with glycans in rows (col 1), abundances in columns
        group1: list[str | int] | None = None,  # First group indices/names; default: from the frame's contrasts
        group2: list[str | int] | None = None,  # Second group indices/names; default: from the frame's contrasts
        motifs: bool = False,  # Analyze motifs instead of sequences
        feature_set: str | list[str] = ["known", "exhaustive"],  # Feature sets to use; exhaustive, known, terminal1, terminal2, terminal3, chemical, graph, custom, size_branch
        paired: bool | None = None,  # Whether samples are paired; default: from the frame
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        min_samples: float = 0.1,  # Min fraction (0-1) of non-zero samples required
        custom_motifs: str | list[str] = [],  # Custom motifs if using 'custom' feature set
        transform: str | None = None,  # Transformation type: "CLR" or "ALR"
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio; a classifier takes no such variance, so it has no effect here
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        filepath: str | Path = '',  # Path to save ROC plot
        multi_score: bool = False,  # Find best multi-glycan score
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        title: str | None = None  # Plot title; None keeps the default, '' removes it
) -> list[tuple[str, float]] | dict[Any, tuple[str, float]] | tuple[LogisticModel, float, list[str]]:  # (feature, ROC AUC) pairs sorted by AUC; with more than two groups, class: (best feature, AUC); with multi_score, (model, ROC AUC of held-out samples, selected features)
    "Calculates ROC curves and AUC scores for glycans/motifs or multi-glycan classifiers"
    if isinstance(df, (str, Path)):
        df = read_abundances(df)
    if group1 is None and isinstance(df, GlycoDataFrame) and df._contrasts:
        group1, group2 = list(df.group1), list(df.group2)
    paired = df.paired if paired is None and isinstance(df, GlycoDataFrame) else bool(paired)
    experiment = "diff" if group2 else "anova"
    df, df_org, group1, group2 = preprocess_data(df, group1 = group1, group2 = group2, experiment = experiment,
                                                 motifs = motifs, impute = impute, min_samples = min_samples,
                                                 transform = transform, feature_set = feature_set, paired = paired, gamma = gamma,
                                                 custom_scale = custom_scale, custom_motifs = custom_motifs, random_state = random_state)
    if multi_score:
        return multi_feature_scoring(df, group1, group2, filepath = filepath, random_state = random_state, title = title,
                                     dag = df_org.attrs.get('motif_dag'))
    auc_scores = {}
    if group2:  # binary comparison
        for feature, a, b in zip(df.index, df[group1].to_numpy(dtype = float), df[group2].to_numpy(dtype = float)):
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) and len(b):
                auc_scores[feature] = _roc_auc(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        sorted_auc_scores = sorted(auc_scores.items(), key = lambda item: abs(item[1] - 0.5), reverse = True)  # an AUC near 0 separates the groups as well as one near 1, by a glycan that falls in group2
        best, res = sorted_auc_scores[0]
        a, b = df.loc[best, group1].to_numpy(dtype = float), df.loc[best, group2].to_numpy(dtype = float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        fpr, tpr = _roc_curve(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        finish(_plot_roc(fpr, tpr, res, f'ROC Curve for {best}' if title is None else title), filepath = filepath)
    else:  # multi-group comparison
        classes = list(dict.fromkeys(group1))  # first-appearance order; a set's order changes with PYTHONHASHSEED
        df = df.groupby(df.index).mean()
        df = df.T  # Ensure features are columns
        df['group'] = group1
        y = np.array([[label == c for c in classes] for label in group1], dtype = float)
        n_classes = y.shape[1]
        sorted_auc_scores, best_fpr, best_tpr = {}, {}, {}
        # sklearn's train_test_split drew from this generator, so a seed keeps its splits
        seed = 42 if random_state is None else random_state if isinstance(random_state, (int, np.integer)) else int(
            np.random.default_rng(random_state).integers(2 ** 32))
        order, n_test = np.random.RandomState(seed).permutation(len(y)), int(np.ceil(0.3 * len(y)))
        test, train = order[:n_test], order[n_test:]
        for feature in df.columns[:-1]:  # exclude the 'group' label column
            x = df[feature].to_numpy(dtype = float)
            for i in range(n_classes):
                if len(np.unique(y[test, i])) < 2:  # Check if the test set is not degenerate
                    continue
                # A logistic fit on one feature orders samples by the sign of its slope, and that sign is the sign of the feature's covariance with the class
                y_score = np.sign((x[train] - x[train].mean()) @ (y[train, i] - y[train, i].mean())) * x[test]
                fpr, tpr, roc_auc = *_roc_curve(y[test, i], y_score), _roc_auc(y[test, i], y_score)
                # Store the best feature for each class based on AUC
                if classes[i] not in sorted_auc_scores or roc_auc > sorted_auc_scores[classes[i]][1]:
                    sorted_auc_scores[classes[i]] = (feature, roc_auc)
                    best_fpr[classes[i]] = fpr
                    best_tpr[classes[i]] = tpr
        # Plot average ROC curves for the best features
        for classy, (best_feature, best_auc) in sorted_auc_scores.items():
            finish(_plot_roc(best_fpr[classy], best_tpr[classy], best_auc,
                             f'Best Feature ROC for {classy}: {best_feature}' if title is None else title),
                   filepath = Path(filepath).with_name(f"{Path(filepath).stem}_{classy}{Path(filepath).suffix}") if filepath else '')
    return sorted_auc_scores


def get_lectin_array(
        df: pd.DataFrame | str | Path,  # DataFrame with samples as rows and lectins as columns, first column containing sample IDs
        group1: list[str | int] | None = None,  # First group sample names or row indices (0-based, or 1-based when no index is 0), or one group label per sample if group2 is omitted; inferred from a GlycoDataFrame's contrasts if omitted
        group2: list[str | int] | None = None,  # Second group sample names or row indices; inferred from a GlycoDataFrame's contrasts if omitted
        paired: bool | None = None,  # Whether samples are paired; inferred from a GlycoDataFrame if omitted
        transform: str = '',  # Optional log2 transformation
        metadata: pd.DataFrame | None = None,  # per-sample variables indexed by the sample IDs of the first column, for formula; default: the frame's metadata
        formula: str | None = None,  # R-style formula over metadata's columns, such as '~ virus * inhibitor', '~ treatment + batch', or '~ treatment + (1 | animal)' for arrays that repeat animals: every sample metadata describes is fit; replaces group1, group2, and paired
        test: str | tuple | list | None = None  # with formula, what to compare: a term, a (variable, level, reference) comparison, or an expression over cells; default: the first term beside a pairing of samples
) -> pd.DataFrame:  # DataFrame with glycan motifs, supporting lectins, effect-size scores (Cohen's d, or omega squared for several groups), p-values, and FDR-corrected p-values
    "Analyzes lectin microarray data by mapping lectin binding patterns to glycan motifs, calculating Cohen's d effect sizes between groups (with a formula, the effect of any comparison of a linear model of the samples' metadata) and testing each motif on the samples' signals of its lectins"
    if formula is not None and (group1 is not None or group2 is not None or paired):
        raise ValueError("formula replaces group1, group2, and paired: name the comparison with test, and pairs as a subject term of the formula.")
    if isinstance(df, (str, Path)):
        df = read_abundances(df)
    in_name, in_prov, contrasts = getattr(df, '_glyco_name', ''), getattr(df, '_provenance', {}), getattr(df,
                                                                                                          '_contrasts',
                                                                                                          {})
    if formula is not None and metadata is None:  # samples are rows here, so the frame's metadata is read for its first column
        stored = getattr(df, '_sample_metadata', None)
        metadata = stored.loc[[s for s in df.iloc[:, 0] if s in stored.index]] if stored is not None else None
    df = df.set_index(df.columns[0])
    df = df[~(df.index.isna() & df.isna().all(axis = 1))]  # a blank spreadsheet row reads as an unnamed all-NaN sample
    if group1 is None and contrasts:
        # A lectin array has its samples in the rows, so the contrasts are read off the index rather than off the columns
        names = list(dict.fromkeys(contrasts.values()))
        group1 = [s for s in df.index if contrasts.get(s) == names[0]]
        group2 = [s for s in df.index if len(names) > 1 and contrasts.get(s) == names[1]]
    if paired is None:
        paired = getattr(df, '_paired', False)
    if formula is not None:
        group1, group2 = df.index.tolist(), None  # every sample, until the formula picks those metadata describes
    if not group1:
        raise ValueError(
            "No groups given: pass group1 (and group2) as lists of sample names or indices; groups are only inferred automatically from a GlycoDataFrame that carries contrasts.")
    alpha = get_alphaN(df.shape[0])
    duplicated_cols = set(df.columns[df.columns.duplicated()])
    if duplicated_cols:
        raise ValueError(
            f'Analysis aborted due to:\nDuplicates found for the following lectin(s): {", ".join(duplicated_cols)}.\nIf you have multiple copies of the same lectin, rename them by adding a suffix in the form of "_<identifier>" (underscore + an identifier).\nFor example, "SNA" may be renamed "SNA_1", "SNA_batch1", etc. ')
    lectin_list = df.columns.tolist()
    if transform not in ('', None, 'log2'):
        raise ValueError(f"get_lectin_array offers transform = 'log2' or '' (none), not {transform!r}.")
    if transform == "log2" and (df.to_numpy(dtype = float) <= 0).any():
        raise ValueError(f"transform = 'log2' needs positive intensities, but {(df.to_numpy(dtype = float) <= 0).sum()} values are zero or negative; negative values usually mean the data are log-transformed already, so leave transform = ''.")
    df = np.log2(df) if transform == "log2" else df
    df = df.T
    if group2 and not isinstance(group1[0], str):
        idx = group1 + group2
        if 0 not in idx and (1 in idx or max(idx) >= df.shape[1]):  # only indices without a 0 can be 1-based; testing group1[0] == 1 read the 0-based [1, 3, 5] vs [0, 2, 4] as 1-based, which swapped the groups and sent -1 to the last sample
            group1 = [k - 1 for k in group1]
            group2 = [k - 1 for k in group2]
        if not all(0 <= k < df.shape[1] for k in group1 + group2):
            raise ValueError(f"group1/group2 indices have to point at the {df.shape[1]} samples (rows), 0-based (0 to {df.shape[1] - 1}) or 1-based (1 to {df.shape[1]}).")
        columns_list = df.columns.tolist()
        group1 = [columns_list[k] for k in group1]
        group2 = [columns_list[k] for k in group2]
    if group2 and (missing := [s for s in group1 + group2 if s not in df.columns]):  # raised a bare KeyError
        raise ValueError(f"Samples {missing} are not in the input; group1/group2 take sample names from the first column (e.g., {', '.join(map(str, df.columns[:3]))}) or row indices.")
    if not group2 and len(group1) != df.shape[1]:
        raise ValueError(f"{len(group1)} group labels were given for {df.shape[1]} samples; without group2, group1 holds one label per sample (row), in row order.")
    if formula is not None:
        if metadata is None:
            raise ValueError("formula needs metadata: per-sample variables indexed by the sample IDs of the first column (a GlycoDataFrame brings its own).")
        design, hypothesis, layout, test, samples, *_ = _formula_setup(df.reset_index(), metadata, formula, test, t = False)
        if layout['C'] is None:
            raise ValueError(f"get_lectin_array compares groups, so test a factor, or a contrast of cells, of '{formula}', not {hypothesis[2]}.")
        df, group1, group2, alpha = df[samples], layout['code'].tolist(), [], get_alphaN(layout['n'])
    df = replace_outliers_winsorization(df)
    lectin_lib = load_lectin_lib()
    if group2:
        mean_scores_per_condition = df[group1 + group2].T.groupby([0] * len(group1) + [1] * len(group2)).mean().T
    else:
        mean_scores_per_condition = df.T.groupby(group1).mean().T
    lectin_variance = mean_scores_per_condition.var(axis = 1)
    idf = np.sqrt(lectin_variance)
    one = formula is not None and len(np.atleast_2d(hypothesis[1])) == 1
    if formula is not None:  # the comparison's estimate over the residual SD (Cohen's d of two groups, given the other terms), or a term's partial omega squared
        res = _model_tests(df.to_numpy(dtype = float), design, hypothesis, layout, spec = test, t = one)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            effect_sizes = np.where(res['sd'] < 1e-6, np.where(np.abs(res['est'][:, 0]) <= 1e-6, 0.0, np.copysign(np.inf, res['est'][:, 0])), res['est'][:, 0] / np.where(res['sd'] < 1e-6, 1, res['sd'])) if one else \
                (res['ssh'] - res['q'] * res['s2']) / (res['ssh'] + (res['n'] - res['q']) * res['s2'])
        group2 = one  # one comparison has a direction, a term of several df only a size
    elif group2:
        df_a, df_b = df[group1], df[group2]
        effect_sizes = cohen_d(df_b.values, df_a.values, paired = paired)[0] if len(df) else [0] * len(df)
    else:
        effect_sizes = omega_squared(df, group1)
    lectin_score_dict = {lec: effect_sizes[i] if group2 or formula is not None else effect_sizes.iloc[i] for i, lec in enumerate(lectin_list)}
    untestable = [lec for lec, s in lectin_score_dict.items() if not np.isfinite(s)]
    if untestable:  # a NaN effect size made its motifs' scores NaN, on which the KMeans tiering below raised
        print(f'Lectin(s) {", ".join(untestable)} have no finite effect size (e.g., fewer than two measured samples per group) and are excluded from analysis.')
    useable_lectin_mapping, motif_mapping = create_lectin_and_motif_mappings([lec for lec in lectin_list if lec not in untestable], lectin_lib)
    df_out = lectin_motif_scoring(useable_lectin_mapping, motif_mapping, lectin_score_dict, lectin_lib, idf)
    # A motif's activity in a sample is the weighted mean of its lectins' standardized signals, and the test is on that activity: lectins that bind alike rise and fall together, so none is evidence of its own
    weights = pd.DataFrame.from_dict(df_out.attrs.pop('weights'), orient = 'index').reindex(index = df_out['motif'], columns = list(useable_lectin_mapping)).fillna(0.0).to_numpy()
    Z = df.loc[list(useable_lectin_mapping)].to_numpy(dtype = float)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        Z = (Z - np.nanmean(Z, axis = 1, keepdims = True)) / np.nanstd(Z, axis = 1, ddof = 1, keepdims = True)
        activity = weights @ np.nan_to_num(Z) / (weights @ np.isfinite(Z))
    if formula is None:
        labels = [0] * len(group1) + [1] * len(group2) if group2 else list(group1)
        activity = activity[:, df.columns.get_indexer(group1 + group2)] if group2 else activity
        design, hypothesis, layout = _group_design(list(range(len(labels))), labels, 'group', subjects = list(range(len(group1))) * 2 if group2 and paired else None)
        test, one = 'group', bool(group2)
    p = _model_tests(activity, design, hypothesis, layout, spec = test, moderate = True, t = one)['p']
    df_out['p-val'] = np.where(np.isfinite(p), p, 1.0)
    df_out['corr p-val'], df_out['significant'] = correct_multiple_testing(df_out['p-val'], alpha)
    df_out = df_out.sort_values(by = ['corr p-val', 'p-val', 'score'], ascending = [True, True, False])
    temp = annotate_dataset(df_out.iloc[:, 0], condense = True)
    occurring_motifs = [temp.columns[temp.iloc[idx].astype(bool)].tolist() for idx in range(len(temp))]
    df_out.insert(1, "named_motifs", occurring_motifs)
    if not group2:
        df_out["change"] = ["different"] * len(df_out)
    df_out.attrs.update(
        {'alpha': alpha, 'n': df.shape[1] if formula is not None else len(group1) + (len(group2) if group2 else 0),
         'test': f"moderated {'t' if one else 'F'}-test of {hypothesis[2]}",
         'transform': transform or None, 'paired': layout['block'] is not None if formula is not None else paired, 'dataset': in_name, 'provenance': in_prov})
    return df_out


@_abundance_input('df')
def get_glycoshift_per_site(
        df: pd.DataFrame | str | Path,  # DataFrame with rows formatted as 'protein_site_composition' in col 1, abundances in remaining cols
        group1: list[str | int] | None = None,  # First group indices/names or group labels for multi-group; default: from the frame's contrasts
        group2: list[str | int] | None = None,  # Second group indices/names; default: from the frame's contrasts
        paired: bool | None = None,  # Whether samples are paired; each pair then has a random intercept, as with formula = '~ group + (1 | subject)'; default: from the frame
        impute: bool = True,  # Replace zeros with impute_biosynthetic predictions
        min_samples: float = 0.2,  # Min fraction (0-1) of samples in which a glycosite was measured
        gamma: float = 0.07,  # Scale uncertainty of a sample's log-ratio, added to the variance of the test
        custom_scale: float | dict = 0,  # Ratio of total signal in group2/group1 for an informed scale model (or group_idx: mean(group)/min(mean(groups)) signal dict for multivariate)
        random_state: int | np.random.Generator | None = None,  # optional random state for reproducibility
        glycan_class: str | None = None,  # Glycan class of the glycoforms ('N', 'O', ...); N-glycan type features (complex, high_Man, hybrid, core/antennary fucose, bisecting) only enter the model for 'N'; default: the dataset's glycan_class metadata, else 'N'
        formula: str | None = None,  # an R-style model of the samples' metadata, instead of group1, group2, and paired (e.g., '~ treatment + C(hour)', or '~ salinity + (1 | plant)' for repeated samples of a plant): each site's glycoform abundances are fit by the design and by its interaction with every glycan feature, so 'Condition' becomes the contrast
        contrast: tuple | str | None = None,  # with formula, the one comparison tested, as in get_differential_expression: (variable, level, reference level), an expression over cells, or a term of one degree of freedom; default: the first term, if a factor of two levels
        metadata: pd.DataFrame | None = None  # with formula, the per-sample variables, indexed by sample name; default: the frame's metadata
) -> pd.DataFrame:  # DataFrame with GLM coefficients and FDR-corrected p-values
    "Analyzes site-specific glycosylation changes in glycoproteomics data using generalized linear models (GLM) with compositional data normalization"
    meta = (getattr(df, '_provenance', None) or {}).get('glycan_class')
    glycan_class = glycan_class or (meta if isinstance(meta, str) else 'N')  # shipped datasets know their class; the composition rules for N-glycan types would call an O-glycan N2F1 high_Man and H1N4 complex
    if formula is not None:
        if group1 or group2 or paired:
            raise ValueError("formula describes the samples by their metadata, so it replaces group1, group2, and paired; leave those out.")
        design, hypothesis, layout, contrast, samples, group1, group2, paired = _formula_setup(df, metadata, formula, contrast, True)
        gcol = GlycoDataFrame(df)._glycan_col or df.columns[0]
        two = len(layout['cells']) == 2
    else:
        paired = df.paired if paired is None and isinstance(df, GlycoDataFrame) else bool(paired)
        two = True
    # The per-site CLR that glycoproteomics get_differential_expression tests: closed within each site (within the cells of a formula's comparison), missing where a sample never measured the site, and only sites measured in two samples per group
    df, df_org, group1, group2 = preprocess_data(df if two else df[[gcol] + samples], group1 = group1, group2 = group2, experiment = "diff" if two else "anova", glycoproteomics = True, impute = impute, min_samples = min_samples,
                                                 custom_scale = custom_scale, paired = paired, random_state = random_state, motif_dag = False)
    if (absent := df_org.attrs.get('absent')) is not None:  # a glycoform missing from a whole group holds a floor there, a level without spread; get_differential_expression tests it on its detection
        df = df.drop(index = absent.index.intersection(df.index))
    df = df[df.max(axis = 1) > df.min(axis = 1)]  # the dominant glycoform that a site with two or three glycoforms is taken against is 0 in every sample, which only shrank the residuals
    if df.empty:
        raise ValueError("No glycosite has a glycoform measured in both groups besides its reference, so no site has a glycan shift to model; get_differential_expression(glycoproteomics = True) tests glycoforms missing from a whole group on their detection.")
    samples = samples if formula is not None else group1 + group2
    alpha = get_alphaN(len(samples) if formula is None else layout['n'])
    df, glycan_features = process_for_glycoshift(df, glycan_class = glycan_class)
    if formula is None:
        contrast = ('group', '2', '1')
        design, hypothesis, layout = _group_design(samples, [1] * len(group1) + [2] * len(group2), contrast, subjects = list(range(len(group1))) * 2 if paired else None, random = True)
    # A sample's glycan profile at a site is the regression of its glycoforms on their features (an intercept and a slope per feature), and a glycan shift is a change of these between samples, so the sample is the unit of replication
    # Over the norm of its weights, each coefficient has the residual variance of one glycoform, which is comparable over all sites and features and moderated over them together
    keys, norm, Y = [], [], []
    for site, g in df.groupby('Glycosite'):
        kept = [c for c in glycan_features if g[c].max() > 0]
        weights = np.linalg.pinv(np.column_stack([np.ones(len(g))] + [g[c].to_numpy(dtype = float) for c in kept]))
        keys += [(site, 'Condition')] + [(site, f'{c}_Condition') for c in kept]
        norm.append(np.linalg.norm(weights, axis = 1))
        Y.append(weights @ g[samples].to_numpy(dtype = float) / norm[-1][:, None])
    fit = _model_tests(np.vstack(Y), design, hypothesis, layout, spec = contrast, moderate = True, scale_var = gamma ** 2)
    res = pd.DataFrame({'coef': fit['est'][:, 0] * np.concatenate(norm), 'pval': fit['p']}, index = pd.MultiIndex.from_tuples(keys)).unstack()
    out = pd.DataFrame(index = res.index)
    for term in ['Condition'] + [f'{c}_Condition' for c in sorted(glycan_features) if f'{c}_Condition' in res['pval']]:
        out[f'{term}_coefficient'] = res[('coef', term)].fillna(0.0)
        out[f'{term}_corr_pval'], out[f'{term}_significant'] = correct_multiple_testing(res[('pval', term)].fillna(1.0), alpha)
    out = out.sort_values(by = 'Condition_corr_pval')
    out.attrs.update({'alpha': alpha, 'n': len(samples), 'test': f"moderated {'paired ' if paired and formula is None else ''}t-test of {hypothesis[2]}"})
    return out
