from __future__ import annotations
import re
from functools import lru_cache
from importlib import resources
from glycowork.glycan_data.loader import pd
from glycowork.motif.graph import graph_to_string, GlycanGraph, _as_graph, _slim
from glycowork.motif.processing import rescue_glycans
from glycowork.motif.regex import compile_component, compile_pattern, trace_matches, _compiled, _known, _residues, _stands_for

GREEK = str.maketrans({'α': 'alpha', 'β': 'beta'})


def _key(name: str  # enzyme name, abbreviation, or alias
         ) -> str:  # comparison key
    "Normalize an enzyme name, so that 'Sialidase A', 'sialidase_A', and 'α2-3,6,8,9 Neuraminidase' all find their row"
    return re.sub(r'[^a-z0-9]', '', name.translate(GREEK).lower())


@lru_cache(maxsize = 1)
def _load_exoglycosidases() -> tuple:  # one record per enzyme
    "Read the shipped table of exoglycosidase specificities"
    with resources.files("glycowork.network").joinpath("exoglycosidases.csv").open(encoding = 'utf-8-sig') as f:
        return tuple(pd.read_csv(f).to_dict('records'))


def get_exoglycosidases() -> pd.DataFrame:  # One row per enzyme: name, abbreviation, aliases, source organism, released residue, glyco-regex, specificity, and reference
    "The shipped exoglycosidase table, whose names and abbreviations digest_glycan accepts"
    return pd.DataFrame(list(_load_exoglycosidases()))


@lru_cache(maxsize = 256)
def _enzyme(name: str  # enzyme name, abbreviation, or a glyco-regular expression
            ) -> tuple:  # (name, released residue, compiled pattern)
    "Resolve one enzyme to its cutting pattern, anchored at a non-reducing end"
    hit = next((r for r in _load_exoglycosidases() if _key(name) in {_key(r['enzyme']), _key(str(r['abbreviation']))} |
                {_key(a) for a in str(r.get('aliases') or '').split(';') if a.strip()}), None)
    pattern = hit['pattern'] if hit else name.removeprefix('r')
    if not pattern.startswith('^'):
        pattern = '^' + pattern  # an exoglycosidase releases a residue from a non-reducing end, never from inside a chain
    try:
        chunks = tuple(compile_pattern(pattern))
    except ValueError as e:
        raise ValueError(f"'{name}' is neither a known exoglycosidase (see get_exoglycosidases()) nor a valid glyco-regular expression: {e}") from e
    if not (steps := compile_component(chunks[0])['steps']) or not steps[0].names:
        raise ValueError(f"The pattern of '{name}' has to start with the residue the enzyme releases, as in 'Galb4(?=-([!Fuca3])-GlcNAc)', not with a branch or a group.")
    if not any(_known(residue) for residue, _ in steps[0].names):
        raise ValueError(f"'{name}' is neither a known exoglycosidase (see get_exoglycosidases()) nor a glyco-regular expression that starts with a known monosaccharide.")
    return (hit['enzyme'] if hit else name, hit['released'] if hit else '', chunks)


def _cut(ggraph: GlycanGraph,  # Glycan graph
         pattern: tuple  # Pattern chunks of one enzyme
         ) -> tuple[GlycanGraph | None, list[str]]:  # Graph without the released residues (None if the enzyme does not cut) and what it released
    "Release every residue that one enzyme's pattern matches, together with the linkage it sat on"
    nodes, up, bonds, labels, _, ends, _ = _residues(ggraph)
    at = {n: i for i, n in enumerate(nodes)}
    first, drop, released = compile_component(pattern[0])['steps'][0], set(), []
    for match in trace_matches(_compiled(pattern), ggraph):
        # the residue the enzyme releases is the one its pattern starts on: a non-reducing end that the first step stands for, which a branch of the match is not
        cut = next((i for i in sorted(at[n] for n in match if n in at) if up[i] >= 0 and ends >> i & 1 and _stands_for(first, *labels[i])), None)
        if cut is None:
            continue
        drop.update((nodes[cut], bonds[cut]))
        released.append(labels[cut][0])
    return (ggraph.subgraph(set(ggraph) - drop), sorted(released)) if drop else (None, [])


@rescue_glycans
def digest_glycan(glycan: str | GlycanGraph,  # Glycan in IUPAC-condensed nomenclature, or its graph
                  enzymes: str | list[str] | None = None,  # Exoglycosidase name(s) or abbreviation(s) from get_exoglycosidases, or glyco-regexes such as 'Galb4(?=-([!Fuca3])-GlcNAc)'; None digests with the whole shipped panel
                  trace: bool = False  # Return every step of the digest instead of only its product
                  ) -> str | pd.DataFrame:  # Digestion product in IUPAC-condensed, or one row per step with the enzyme, what it released, and the product
    "Digest a glycan in silico: each exoglycosidase releases the terminal residues its pattern matches, until nothing is left to cut"
    ggraph, steps = _slim(_as_graph(glycan)), []
    if enzymes is None:
        enzymes = [r['enzyme'] for r in _load_exoglycosidases()]
    panel = [_enzyme(e) for e in ([enzymes] if isinstance(enzymes, str) else enzymes)]
    while True:
        before = len(steps)
        for name, _, pattern in panel:
            while (rest := _cut(ggraph, pattern))[0] is not None:
                ggraph = rest[0]
                steps.append({'step': len(steps) + 1, 'enzyme': name, 'released': ' + '.join(rest[1]), 'product': graph_to_string(ggraph)})
        if len(steps) == before:  # a whole pass without a cut: the digest is complete
            break
    return pd.DataFrame(steps, columns = ['step', 'enzyme', 'released', 'product']) if trace else (
        steps[-1]['product'] if steps else graph_to_string(ggraph))
