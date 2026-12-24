import re
import warnings
from functools import reduce
from itertools import product as iter_product
import numpy as np
import pandas as pd


def _parse_formula(formula: str # right-hand side of an R-style formula, such as '~ genotype * treatment + age' or '~ group * day + (1 | subject)'
                   ) -> tuple[list[tuple[str, ...]], list[str], str | None]: # (terms by degree, then by first appearance, each a tuple of variable names; variables that C() makes categorical; the variable of a random intercept, or None)
    "Expands an R-style formula into its terms: + adds and - removes terms, a:b is an interaction, a * b is a + b + a:b, (a + b + c)^2 is every term of up to two of them, parentheses group, C(x) makes a numeric x categorical, (1 | subject) gives each subject a random intercept, and `backticks` quote names with spaces or symbols. 0, 1 and - 1 are accepted and change nothing, since every model keeps its intercept and contrasts are taken over cells"
    lhs, tilde, rhs = formula.partition('~')
    if tilde and lhs.strip():
        raise ValueError(f"'{formula}' has a left-hand side, but every glycan or motif is the response; give only the right-hand side, such as '~ group + age'.")
    tokens, pos, order, forced = re.findall(r"`[^`]*`|[A-Za-z_.][\w.]*|\d+(?:\.\d*)?|\S", rhs if tilde else lhs), [0], {}, []
    random = [tokens[i + 3].strip('`') for i in range(len(tokens) - 4) if tokens[i:i + 3] == ['(', '1', '|'] and re.fullmatch(r"`[^`]+`|[A-Za-z_.][\w.]*", tokens[i + 3]) and tokens[i + 4] == ')' and (i == 0 or tokens[i - 1] == '+') and tokens[i + 5:i + 6] in ([], ['+'], ['-'])]
    if tokens.count('|') != len(random) or len(random) > 1:
        raise ValueError(f"'{formula}': a random effect is one intercept per level of one variable, added as + (1 | subject).")
    if random:
        i = tokens.index('|') - 2
        tokens[i:i + 5] = ['0']  # a constant, which adds no term

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take(expected = None):
        tok = peek()
        if expected is not None and tok != expected:
            raise ValueError(f"'{formula}': expected '{expected}' " + ("at its end." if tok is None else f"before '{tok}'."))
        pos[0] += 1
        return tok

    def atom():
        tok = take()
        if tok == '(':
            part = expr()
            take(')')
            return part
        if tok in ('0', '1'):
            return tok
        if tok == 'C' and peek() == '(':
            take('(')
            part = atom()
            take(')')
            if isinstance(part, str) or len(part) != 1 or len(part[0]) != 1:
                raise ValueError(f"'{formula}': C() takes the name of one variable.")
            forced.extend(part[0])
            return part
        if tok is None or not re.fullmatch(r"`[^`]+`|[A-Za-z_.][\w.]*", tok):
            raise ValueError(f"'{formula}': unexpected " + ("end." if tok is None else f"'{tok}'; a name with spaces or symbols goes in `backticks`."))
        order.setdefault(tok.strip('`'), len(order))
        return [frozenset([tok.strip('`')])]

    def combine(left, right, keep):  # a * b keeps a and b besides their products, a : b only the products
        if isinstance(left, str) or isinstance(right, str):
            raise ValueError(f"'{formula}': 0 and 1 stand alone, as in '~ 0 + group'.")
        return (left + right if keep else []) + [s | t for s in left for t in right]

    def power():
        left = atom()
        if peek() == '^':
            take()
            if not (tok := take() or '').isdigit() or int(tok) < 1:
                raise ValueError(f"'{formula}': ^ takes a positive whole number, as in '(a + b + c)^2'.")
            base = left
            for _ in range(int(tok) - 1):
                left = combine(left, base, True)
        return left

    def interaction():
        left = power()
        while peek() == ':':
            take()
            left = combine(left, power(), False)
        return left

    def product():
        left = interaction()
        while peek() == '*':
            take()
            left = combine(left, interaction(), True)
        return left

    def expr():
        added, removed = [], []
        sign = take() if peek() in ('+', '-') else '+'
        while True:
            part = product()
            (added if sign == '+' else removed).extend([] if isinstance(part, str) else part)
            if peek() not in ('+', '-'):
                return [t for i, t in enumerate(added) if t not in removed and t not in added[:i]]
            sign = take()

    terms = expr()
    if peek() is not None:
        raise ValueError(f"'{formula}': unexpected '{peek()}'.")
    if not terms:
        raise ValueError(f"'{formula}' has no terms{' to test beside its random effect' if random else ''}; name at least one variable, such as '~ group'.")
    if random and any(random[0] in t for t in terms):
        raise ValueError(f"'{formula}' has '{random[0]}' both as a term and as a random effect; keep one of them.")
    return [tuple(sorted(t, key = order.get)) for t in sorted(terms, key = len)], list(dict.fromkeys(forced)), random[0] if random else None  # a stable sort, so terms of one degree keep their order of appearance


def _encode(design: dict, # from _design_matrix
            values: dict # variable -> one value per wanted row: a level of a categorical variable (None for the equal-weight average over its levels) or the value of a numeric one (None for its mean); a variable left out is None throughout
            ) -> tuple[np.ndarray, list[str]]: # (rows of the model matrix, column names)
    "The model-matrix rows of given variable values, with the coding of the design. Each column is a product of one feature per variable, so a variable left as None is averaged over all its levels with equal weights in one step, which is the mean over every combination of them"
    n, feats, labels = len(next(iter(values.values()))), {}, {}
    for v, lv in design['levels'].items():
        feats[v] = np.array([[1 / len(lv)] * len(lv) if x is None else [float(str(x) == l) for l in lv] for x in values.get(v, [None] * n)]).reshape(n, len(lv))
        labels[v] = [f"{v}[{l}]" for l in lv]
    for v, c in design['centers'].items():
        feats[v], labels[v] = np.array([0.0 if x is None else float(x) - c for x in values.get(v, [None] * n)]).reshape(n, 1), [v]
    cols, names = [np.ones(n)], ['Intercept']
    for t in design['terms']:
        block, bnames = [np.ones(n)], ['']
        for v, how in zip(t, design['coding'][t]):
            F, lab = (feats[v][:, 1:], labels[v][1:]) if how == 'contrast' else (feats[v], labels[v])
            block = [b * F[:, j] for j in range(F.shape[1]) for b in block]  # the first variable varies fastest, as in R
            bnames = [f"{bn}:{ln}" if bn else ln for ln in lab for bn in bnames]
        cols, names = cols + block, names + bnames
    return np.column_stack(cols), names


def _design_matrix(metadata: pd.DataFrame | pd.Series, # per-sample variables, indexed by sample name (a named Series for one variable)
                   formula: str, # right-hand side of an R-style formula over metadata's columns, as for _parse_formula
                   samples: list | None = None # sample names in column order; default: metadata's index
                   ) -> dict: # 'X' (samples x columns), 'columns', 'terms', 'term_columns' (term -> column positions), 'coding' (term -> 'contrast', 'indicator' or 'numeric' per variable), 'levels' (categorical variable -> levels), 'centers' (numeric variable -> mean), 'absorbed' (terms the model absorbs whole), 'kept', 'names' and 'alias' (for _hypothesis), 'data' (the variables of the formula per sample), 'samples', 'formula', 'random' (the variable of a random intercept, or None) and 'blocks' (its level per sample, as an integer)
    "Builds the model matrix of an R-style formula as R does: an intercept, treatment coding with the first level as reference (pandas categories keep their order, other values are sorted), a factor coded by indicators where the term without it is absent from the model, and interactions as products of their columns; numeric variables are centered, so cells are compared at their mean. A column constant within the levels of a finer factor outside its term (a factor that varies only between subjects, beside subject) is absorbed, as R aliases it, with a warning; a column that other columns explain otherwise raises, naming an empty combination of levels where there is one"
    terms, forced, random = _parse_formula(formula)
    meta = metadata.to_frame() if isinstance(metadata, pd.Series) else metadata
    samples = list(meta.index) if samples is None else list(samples)
    variables = list(dict.fromkeys(v for t in terms for v in t)) + [random] * (random is not None)
    if missing := [v for v in variables if v not in meta.columns]:
        raise ValueError(f"The formula '{formula}' uses {missing}, which metadata lacks; its columns are {list(meta.columns)}.")
    if meta.index.duplicated().any():
        raise ValueError(f"metadata lists samples more than once ({meta.index[meta.index.duplicated()].unique().tolist()[:5]}); give one row per sample.")
    if absent := [s for s in samples if s not in meta.index]:
        raise ValueError(f"metadata has no row for samples {absent[:5]}{' ...' if len(absent) > 5 else ''}; index it by sample name, with a row for every sample tested.")
    meta = meta.loc[samples, variables]
    if meta.isna().any().any():
        raise ValueError(f"metadata has missing values for {meta.index[meta.isna().any(axis = 1)].tolist()[:5]} in {meta.columns[meta.isna().any()].tolist()}; every tested sample needs a value, and samples left out of metadata (metadata.dropna()) are not tested.")
    levels, centers, blocks = {}, {}, None
    if random is not None:
        variables, blocks = variables[:-1], pd.factorize(meta[random].astype(str))[0]
        if blocks.max() + 1 == len(blocks) or blocks.max() < 1:
            raise ValueError(f"(1 | {random}) needs repeated samples of several levels of '{random}', and {'every sample has a level of its own' if blocks.max() else 'all samples share one'}; leave it out of the formula.")
    for v in variables:
        col = meta[v]
        if col.astype(str).nunique() < 2:
            raise ValueError(f"'{v}' is {col.iloc[0]!r} for every sample tested, so it cannot explain anything; leave it out of the formula.")
        if v in forced or not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            seen, vals = set(col.astype(str)), list(col.cat.categories) if isinstance(col.dtype, pd.CategoricalDtype) else list(col.unique())
            if not isinstance(col.dtype, pd.CategoricalDtype):
                try:
                    vals = sorted(vals)
                except TypeError:
                    vals = sorted(vals, key = str)
            levels[v] = [str(x) for x in vals if str(x) in seen]
        else:
            centers[v] = float(col.mean())
    # R's rule: a factor is coded by contrasts where the term without it is in the model (the intercept stands for the empty term), otherwise by indicators
    present, coding = {frozenset()}, {}
    for t in terms:
        coding[t] = tuple('numeric' if v in centers else 'contrast' if frozenset(t) - {v} in present else 'indicator' for v in t)
        present.add(frozenset(t))
    design = dict(terms = terms, coding = coding, levels = levels, centers = centers, data = meta, samples = samples, formula = formula, random = random, blocks = blocks)
    X, names = _encode(design, {v: meta[v].tolist() for v in variables})
    widths = [int(np.prod([len(levels[v]) - (how == 'contrast') if how != 'numeric' else 1 for v, how in zip(t, coding[t])])) for t in terms]
    ends, gone = np.cumsum([1] + widths), []
    span = {t: list(range(ends[i], ends[i + 1])) for i, t in enumerate(terms)}
    for s, t in [(u[0], t) for u in terms for t in terms if len(u) == 1 and u[0] in levels and u[0] not in t and all(len(levels[v]) < len(levels[u[0]]) for v in t if v in levels)]:
        # a column constant within the levels of a finer factor outside its term (a factor that varies only between subjects, beside subject) is absorbed, as R aliases it; an empty one is a combination nobody was measured in
        cand = [c for c in span[t] if c not in gone and X[:, c].any()]
        gone += [c for c, flat in zip(cand, (pd.DataFrame(X[:, cand]).groupby(meta[s].astype(str).to_numpy()).nunique() <= 1).all().to_numpy()) if flat]
    kept, absorbed = [j for j in range(X.shape[1]) if j not in gone], [t for t in terms if set(span[t]) <= set(gone)]
    if np.linalg.matrix_rank(X[:, kept]) < len(kept):
        c = next(c for i, c in enumerate(kept) if np.linalg.matrix_rank(X[:, kept[:i + 1]]) <= i)  # the first column the ones before it explain
        t = next(t for t in terms if c in span[t])
        cats = [v for v in t if v in levels]
        seen = set(zip(*(meta[v].astype(str) for v in cats)))
        if len(cats) > 1 and (hole := next((c for c in iter_product(*(levels[v] for v in cats)) if c not in seen), None)):
            raise ValueError(f"No sample has {', '.join(f'{v} = {l}' for v, l in zip(cats, hole))}, so '{':'.join(t)}' cannot be estimated; leave it out of the formula, or restrict metadata to samples whose combinations were all measured.")
        raise ValueError(f"'{':'.join(t)}' is confounded with the terms before it in '{formula}' (some of its levels, or a combination of them, are constant within their levels or repeat them), so their effects cannot be told apart; a variable that combines others, such as a group named by salinity and treatment, goes in as those variables.")
    if gone:
        parts = [':'.join(t) if t in absorbed else names[c] for t in terms for c in (span[t][:1] if t in absorbed else span[t]) if c in gone]
        warnings.warn(f"In '{formula}', {' and '.join(repr(x) for x in parts)} only {'varies' if len(parts) == 1 else 'vary'} between the levels of other terms (as a factor that varies only between subjects does beside subject), so the model absorbs {'it' if len(parts) == 1 else 'them'} and cannot test {'it' if len(parts) == 1 else 'them'}.")
    rest = [j for j in range(X.shape[1]) if j not in kept]
    design.update(X = X[:, kept], columns = [names[j] for j in kept], absorbed = absorbed, kept = kept, names = names, alias = np.linalg.lstsq(X[:, kept], X[:, rest], rcond = None)[0],
                  term_columns = {t: [kept.index(j) for j in span[t] if j in kept] for t in terms})
    return design


def _hypothesis(design: dict, # from _design_matrix
                contrast: str | tuple | list | np.ndarray # a term of the formula ('genotype:treatment'); a comparison of two levels of a categorical variable, (variable, level, reference); a linear expression over cells ('KO:drug - KO:ctrl - (WT:drug - WT:ctrl)'); a list of such comparisons or expressions, tested together; or a matrix over the design's columns
                ) -> tuple[list[int], np.ndarray, str]: # (the design columns of the model the hypothesis is tested in, its rows over those columns, a label)
    "Turns a contrast into rows of a linear hypothesis. A term is tested against the model of every term that does not contain it (type II, as car's Anova does, so a main effect beside its interaction is tested in the additive model); every other form compares cell means of the full model. A cell is a level of one or more categorical variables, joined by ':' and written variable[level] where a level name is shared or looks like a number; the categorical variables a cell leaves out are averaged over their levels with equal weights, numeric variables sit at their mean, and the coefficients of the cells sum to zero"
    p, levels = len(design['columns']), design['levels']
    if isinstance(contrast, str) and (term := next((t for t in design['terms'] if frozenset(t) == frozenset(re.sub(r"^C\((.+)\)$", r"\1", x.strip()).strip('`') for x in contrast.split(':'))), None)):
        if term in design['absorbed']:
            raise ValueError(f"'{':'.join(term)}' varies only between the levels of a finer factor of '{design['formula']}', which absorbed it, so this model cannot test it; test it in a model without that factor.")
        within = [t for t in design['terms'] if not frozenset(term) <= frozenset(t)]
        cols = sorted([0] + [c for t in within + [term] for c in design['term_columns'][t]])
        return cols, np.eye(len(cols))[[cols.index(c) for c in design['term_columns'][term]]], ':'.join(term)
    if isinstance(contrast, np.ndarray) or (isinstance(contrast, list) and contrast and not isinstance(contrast[0], (str, tuple))):
        L, label = np.atleast_2d(np.asarray(contrast, dtype = float)), 'contrast matrix'
        if L.shape[1] != p:
            raise ValueError(f"A contrast matrix needs one column per design column ({p}: {design['columns']}).")
    elif isinstance(contrast, list):
        parts = [_hypothesis(design, c) for c in contrast]
        if any(cols != list(range(p)) for cols, _, _ in parts):
            raise ValueError("A list of contrasts takes comparisons and expressions over cells, or terms no other term contains; test any other term on its own.")
        L, label = np.vstack([part[1] for part in parts]), ' & '.join(part[2] for part in parts)
    else:
        if isinstance(contrast, tuple):
            if len(contrast) != 3 or contrast[0] not in levels:
                raise ValueError(f"A comparison is (variable, level, reference) with a categorical variable of the formula ({list(levels)}).")
            v, a, b = contrast[0], str(contrast[1]), str(contrast[2])
            if unknown := [x for x in (a, b) if x not in levels[v]]:
                raise ValueError(f"'{unknown[0]}' is not a level of {v} ({levels[v]}).")
            expr = label = f"{v}: {a} vs {b}"
            form = {((v, b),): -1.0, ((v, a),): float(a != b)}
        else:
            expr = label = contrast
        tokens, pos = re.findall(r"`[^`]*`(?:\[[^\]]*\])?|[\w.]+(?:\[[^\]]*\])?|\S", expr), [0]

        def peek():
            return tokens[pos[0]] if pos[0] < len(tokens) else None

        def take():
            pos[0] += 1
            return tokens[pos[0] - 1] if pos[0] <= len(tokens) else None

        def resolve(part):  # one level of a cell, as (variable, level)
            if m := re.fullmatch(r"`?([^`\[]+)`?\[([^\]]+)\]", part):
                if m.group(1) not in levels or m.group(2) not in levels[m.group(1)]:
                    raise ValueError(f"'{expr}': {part} is not a level of a categorical variable of the formula ({levels}).")
                return m.group(1), m.group(2)
            hits = [v for v, lv in levels.items() if part.strip('`') in lv]
            if len(hits) != 1:
                raise ValueError(f"'{expr}': {part} is " + (f"a level of {hits}; write it as {hits[0]}[{part.strip('`')}]." if hits else f"not a level of a categorical variable of the formula ({levels}); quote names with spaces or symbols in `backticks`."))
            return hits[0], part.strip('`')

        def factor():  # a linear form, {cell: coefficient}, with the constant under None
            tok = take()
            if tok == '(':
                form = terms()
                if take() != ')':
                    raise ValueError(f"'{expr}': a parenthesis is not closed.")
                return form
            if tok is not None and re.fullmatch(r"\d+(\.\d*)?|\.\d+", tok):
                return {None: float(tok)}
            if tok is None or tok in '+-*/():':
                raise ValueError(f"'{expr}': unexpected " + ("end." if tok is None else f"'{tok}'."))
            cell = [resolve(tok)]
            while peek() == ':':
                take()
                cell.append(resolve(take() or ''))
            if len({v for v, _ in cell}) < len(cell):
                raise ValueError(f"'{expr}': a cell names each variable once.")
            return {tuple(sorted(cell)): 1.0}

        def products():
            form = factor()
            while peek() in ('*', '/'):
                op, other = take(), factor()
                if op == '*' and set(form) == {None}:
                    form, other = other, form
                if set(other) != {None} or (op == '/' and other[None] == 0):
                    raise ValueError(f"'{expr}': cells are multiplied and divided only by nonzero numbers.")
                form = {c: x * (other[None] if op == '*' else 1 / other[None]) for c, x in form.items()}
            return form

        def terms():
            form, sign = {}, take() if peek() in ('+', '-') else '+'
            while True:
                for c, x in products().items():
                    form[c] = form.get(c, 0.0) + (x if sign == '+' else -x)
                if peek() not in ('+', '-'):
                    return form
                sign = take()

        if not isinstance(contrast, tuple):
            form = terms()
            if peek() is not None:
                raise ValueError(f"'{expr}': unexpected '{peek()}'.")
        cells = [c for c in form if c is not None]
        if form.get(None, 0.0) != 0 or not cells:
            raise ValueError(f"'{expr}': a contrast compares cells and holds no constant term.")
        full = np.atleast_2d(np.array([form[c] for c in cells]) @ _encode(design, {v: [dict(c).get(v) for c in cells] for v in levels})[0])
        if abs(full[0, 0]) > 1e-9:
            raise ValueError(f"'{expr}': the coefficients of its cells sum to {full[0, 0]:g}, not 0, so it tests a level rather than a difference; compare cells, as in 'a - b'.")
        L = full[:, design['kept']]
        off = np.abs(L @ design['alias'] - np.delete(full, design['kept'], axis = 1)).max(axis = 0, initial = 0) > 1e-9  # estimable only if it gives the absorbed columns what their kept equivalents imply
        if off.any():
            raise ValueError(f"'{expr}' compares levels the model absorbs ({', '.join(np.delete(np.array(design['names']), design['kept'])[off])}), so it is not estimable; compare cells within the levels of the factor that absorbs them.")
    if (np.abs(L).max(axis = 1) < 1e-9).any():
        raise ValueError(f"The contrast {label} is zero: its cells cancel out.")
    if np.linalg.matrix_rank(L) < len(L):
        raise ValueError(f"The rows of {label} are not linearly independent.")
    return list(range(p)), L, label


def _layout(design: dict, # from _design_matrix
            hypothesis: tuple # (cols, L, label) from _hypothesis
            ) -> dict: # 'variables' (the categorical variables that form the cells), 'cells' (cell tuples in level order), 'code' (cell index per sample), 'C' (the hypothesis over the cell means, or None where it involves a numeric variable), 'involved' (per cell, whether the hypothesis compares it), 'tested' (the cell variables whose levels it compares), 'term' (the term it tests, or None), 'block' (a factor pairing samples within its levels, or None), 'reduced' (the design of the cells and the block alone, or None where that is the design), 'units' (independent units per cell: its samples, or with a random effect the levels of it they come from), 'n' (independent units in all, for the sample-size aware alpha: samples of one subject that share the tested variables are one)
    "The cells a hypothesis is about: the combinations of the categorical variables it involves and of those that share a term with them, so that a covariate or a block of subjects forms no cells, while a factor that interacts with a tested one does. Preprocessing, floors, absent features, variance and effect-size columns, and decompositions all work within these cells"
    levels, cols, L, label = design['levels'], list(hypothesis[0]), np.atleast_2d(hypothesis[1]), hypothesis[2]
    term = next((t for t in design['terms'] if ':'.join(t) == label), None)
    owner, weight = {c: t for t in design['terms'] for c in design['term_columns'][t]}, np.abs(L).max(axis = 0)
    touched = list(term) if term else [v for j, c in enumerate(cols) if weight[j] > 1e-12 and c in owner for v in owner[c]]
    cvars = {v for v in touched if v in levels}
    while True:
        more = {v for t in design['terms'] if cvars & set(t) for v in t if v in levels} - cvars
        if not more:
            break
        cvars |= more
    cvars = [v for v in levels if v in cvars]
    data = design['data']
    keys = list(zip(*(data[v].astype(str) for v in cvars))) if cvars else [()] * len(data)
    grid = list(iter_product(*(levels[v] for v in cvars)))
    cells = [g for g in grid if g in set(keys)]
    code, C, present = np.array([cells.index(k) for k in keys]), None, [grid.index(c) for c in cells]

    def kron(parts):  # an operator over the grid of cells, one factor per variable, the first varying slowest
        return reduce(np.kron, [parts(v, len(levels[v])) for v in cvars], np.ones((1, 1)))

    T = _encode(design, {v: [c[i] for c in cells] for i, v in enumerate(cvars)})[0][:, design['kept']] if cvars else None
    if term and all(v in levels for v in term):  # the term's own effects: contrasts over its variables, averaged over the other cell variables
        s, vt = np.linalg.svd(kron(lambda v, k: np.eye(k) - 1 / k if v in term else np.full((k, k), 1 / k)))[1:]
        C = vt[:int((s > 1e-9).sum())][:, present]
        if len(C) == 1:  # one df: on the scale and in the direction of the term's coefficient, which is what the test estimates
            C = C / (C @ T[:, cols[int(np.flatnonzero(np.abs(L[0]) > 1e-12)[0])]])
    elif not term and cvars:
        A = L @ np.linalg.pinv(T)
        C = A if np.abs(A @ T - L).max() < 1e-8 * max(np.abs(L).max(), 1) else None
    C = None if C is None else np.round(C, 12)  # coefficients such as 1 and -1 exactly, which the inverses leave a few ulps off
    involved = np.abs(C).max(axis = 0) > 1e-9 if C is not None else np.ones(len(cells), dtype = bool)
    tested = []
    if C is not None:
        Cg = np.zeros((len(C), len(grid)))
        Cg[:, present] = C
        tested = [v for v in cvars if np.abs(Cg @ (np.eye(len(grid)) - kron(lambda u, k: np.full((k, k), 1 / k) if u == v else np.eye(k)))).max() > 1e-9]  # C applied to what varies with v (its effects and their interactions) leaves something
    block = next((v for v in levels if v not in cvars and (v,) in design['terms'] and not any(v in t for t in design['terms'] if t != (v,)) and design['coding'][(v,)] == ('contrast',)
                  and data[v].astype(str).value_counts().max() <= 2), None)
    keep = [t for t in design['terms'] if set(t) <= set(cvars)] + ([(block,)] if block else [])
    reduced = None
    if cvars and len(keep) < len(design['terms']):
        meta = pd.DataFrame({v: pd.Categorical(data[v].astype(str), categories = levels[v]) for v in cvars + ([block] if block else [])}, index = data.index)
        if design['random']:
            meta[design['random']] = data[design['random']]
        reduced = _design_matrix(meta, '~ ' + ' + '.join([':'.join(f'`{v}`' for v in t) for t in keep] + [f"(1 | `{design['random']}`)"] * bool(design['random'])), samples = design['samples'])
    units = [int((code == c).sum()) if design['random'] is None else len(set(design['blocks'][code == c])) for c in range(len(cells))]
    n = len(data) if design['random'] is None else sum(units) if C is not None else len(np.unique(np.column_stack([design['blocks'], design['X'][:, [c for j, c in enumerate(cols) if weight[j] > 1e-12]]]), axis = 0))
    return dict(variables = cvars, cells = cells, code = code, C = C, involved = involved, tested = tested, term = term, block = block, reduced = reduced, units = units, n = n)
