from __future__ import annotations
import ast
import os
import sys
import warnings
from pathlib import Path
from threading import Lock
from types import ModuleType
import pandas as pd
import numpy as np
import re
from collections import Counter, deque, defaultdict
from functools import partial, lru_cache
from weakref import WeakKeyDictionary

from glycowork.glycan_data import loader
from glycowork.glycan_data.loader import lib, linkages, motif_list, unwrap, Sia, resolve_motif_name, nx
from glycowork.motif.graph import subgraph_isomorphism, graph_to_string, compare_glycans, graph_to_string_int, expand_termini_list, build_wildcard_cache, _sl, _has_o, categorical_node_match_wildcard, PTM_REGEX, LINKAGE_LABEL, GlycanGraph, _glycan_graph, _as_graph, _glycan_features, _slim, _topologies, _roots, _negation_parts, _with_termini, _ANY_ORDER
from glycowork.motif.processing import get_possible_monosaccharides, IUPAC_to_SMILES, get_lib, rescue_glycans, is_composition, canonicalize_composition, split_glycoform_id, GLYCOFORM_ID
from glycowork.motif.regex import get_match, compile_pattern, compile_component, _residues, _stands_for


LINKAGE_NODE_PATTERN = re.compile(r'^[ab?]?[0-9?/]+-[0-9?/]+$')
_WILDCARD_RE = re.compile(r'(?<![A-Za-z0-9])(?:Monosaccharide|HexNAcOS|HexNAcOP|HexNAc|HexAOS|HexOS|HexOP|HexNS|HexN|HexA|dHexNAc|dHex|Hex|Sia|Pen)(?![A-Za-z0-9])')
_STRUCTURAL_ALDITOL = re.compile(r'(?:Thre|Ery|Rib|Gro|Ara)[A-Za-z0-9]*-ol$')
_REGEX_LOOKAROUND = re.compile(r'\(\?<?[=!][^()]*\)')
# Residue profile of each topology graph, keyed on the lru-cached feasible graphs so that a dataset with many floating glycans profiles each database glycan once
_RESIDUE_CACHE = WeakKeyDictionary()
_CHUNK_SIZE = 100  # glycans that a worker process of annotate_dataset(n_jobs = ...) annotates at a time
_MIN_PARALLEL = 4000  # glycans from which splitting a dataset makes up for starting the workers; one with a floating part takes as long as 20 others and counts as such
_MAIN_LOCK = Lock()  # held while __main__ is replaced, as a second thread would otherwise take the replacement for the original


def _motif_sequence(
        label: str # Motif label as produced by annotate_dataset/quantify_motifs
) -> tuple[str, list[str]]: # (IUPAC-condensed sequence, monosaccharide termini spec)
    "Resolves a motif label to the sequence and termini spec it was counted with"
    if (hit := resolve_motif_name(label)) is not None:
        return hit
    s = label[9:] if label.startswith('Terminal_') else label
    # Terminal_ columns were counted with a pinned non-reducing end, exhaustive ones position-agnostically
    return s, (['terminal'] if label.startswith('Terminal_') else ['flexible']) + ['flexible'] * (s.count('(') - (1 if s.endswith(')') else 0))


def _motif_ambiguity(
        label: str # Motif label as produced by annotate_dataset/quantify_motifs
) -> tuple[int, bool, int, int]: # Sort key; lower is more specific
    "Ranks a motif label by information content, since wildcards, ambiguous linkages, and unpinned termini convey less than the concrete forms they abstract and can be longer than them"
    s, sp = _motif_sequence(label)
    # A glyco-regex spells its own syntax with '?' and '/', neither of which is the linkage ambiguity this rank is about
    s = _REGEX_LOOKAROUND.sub('', s[1:]) if s.startswith('r') else s
    return (len(_WILDCARD_RE.findall(s)) + s.count('?') + s.count('/'), resolve_motif_name(label) is None,
            -sum(t != 'flexible' for t in sp), -len(s))


def _is_chain(
        g: GlycanGraph  # Motif graph
) -> bool:  # Whether the motif is a rootward chain, i.e., node i + 1 is the only parent of node i
    "Tells chain motifs, which get_k_saccharides compares residue by residue"
    return all(k in g.succ.get(k + 1, ()) for k in range(len(g) - 1)) and sum(map(len, g.succ.values())) == len(g) - 1


def _count_motifs(
        ggraphs: list[GlycanGraph | nx.DiGraph],  # Glycan graphs, with termini wherever the motifs carry them
        gmotifs: list[GlycanGraph | nx.DiGraph | list],  # Motif graphs, with their termini, and compiled glyco-regexes
        termini_list: list = []  # Termini spec of each motif
) -> np.ndarray:  # Occurrences, one row per glycan and one column per motif
    "Counts motifs as subgraph_isomorphism and get_match would, in all glycans at once: a motif's subtree sits on a glycan node as often as the product, over its branches, of how often each sits on a child of that node, computed only for nodes whose label fits and once for a subtree that several motifs share"
    ggraphs, labels, lab, parent, gid = [_with_termini(_slim(g)) if termini_list else _slim(g) for g in ggraphs], {}, [], [], []
    for i, g in enumerate(ggraphs):
        o, at = _has_o(g), dict(zip(g, range(len(lab), len(lab) + len(g))))
        for n, d in g.nodes.items():
            lab.append(labels.setdefault((d['string_labels'], d.get('termini', 'flexible'), o), len(labels)))
            parent.append(at[g.pred[n][0]] if g.pred[n] else -2)  # -2 for a root, as subtree's padding is -1
            gid.append(i)
    lab, parent, gid = (np.array(x, dtype = int) for x in (lab, parent, gid))
    # A negated motif is counted without its negated part; a glycan that also holds the motif with the residue it negates is left to subgraph_isomorphism
    gmotifs = [m if isinstance(m, list) else _with_termini(_slim(m), termini_list = termini_list[j]) if termini_list and termini_list[j] else _slim(m) for j, m in enumerate(gmotifs)]
    parts = [None if isinstance(m, list) else _negation_parts(m, termini_list = termini_list[j] if termini_list else ())[::3] if any('!' in l for l in _sl(m)) else (m, None) for j, m in enumerate(gmotifs)]
    # A glyco-regex needs the residues of every chunk it must match in a single form
    chunks = [{l for c in map(compile_component, m) if c['min'] and not c['absent'] and len(c['motifs']) == 1 and '!' not in c['motifs'][0]
               for l in _sl(_glycan_graph(c['motifs'][0]))} if isinstance(m, list) else set() for m in gmotifs]
    ptm = {l: l if LINKAGE_LABEL.match(l) else PTM_REGEX.sub('O', l) for l in {l for l, _, _ in labels}.union(*chunks, *(_sl(p) for pair in parts if pair for p in pair if p is not None))}
    nm = categorical_node_match_wildcard('string_labels', 'unknown', build_wildcard_cache(set(ptm) | set(ptm.values())), 'termini', 'flexible')
    # Both sides are PTM-wildcarded as soon as either graph has a PTM of unknown position, and then keep the label as written, whose stated positions still have to agree
    node = lambda l, t, o: {'string_labels': ptm[l], 'termini': t, 'ptm': l} if o and ptm[l] != l else {'string_labels': l, 'termini': t}
    nodes, where, index, found = [(o, node(l, t, o), node(l, t, True)) for l, t, o in labels], {}, {}, []

    def fitting(l, t, o):  # glycan nodes that motif label l at position t fits, o telling whether its motif has a PTM of unknown position
        if (l, t, o) not in where:
            plain, wild = node(l, t, o), node(l, t, True)
            where[l, t, o] = np.flatnonzero(np.array([nm(w if o else p, wild if go else plain) for go, p, w in nodes], dtype = bool)[lab])
        return where[l, t, o]

    def subtree(m, n):  # index in found of motif m's subtree below n: the glycan nodes it sits on, how often, and those where a child fits two of its branches, so that the product counts too much
        kids = sorted(subtree(m, c) for c in m.succ[n])
        key = (m.nodes[n]['string_labels'], m.nodes[n].get('termini', 'flexible'), _has_o(m), *kids)
        if key not in index:
            at, shared = fitting(*key[:3]) if all(len(found[c][0]) for c in kids) else lab[:0], []
            times = np.ones(len(at))
            for k, (below, copies, tied) in enumerate(found[c] for c in kids):
                if not len(at):
                    break
                slot = np.searchsorted(at, parent[below])
                hit = np.append(at, -1)[slot] == parent[below]
                total = np.bincount(slot[hit], copies[hit], len(at))
                shared += [tied, *(np.intersect1d(below, found[c][0], assume_unique = True) for c in kids[:k])]
                at, times = at[total > 0], (times * total)[total > 0]
            index[key] = len(found)
            found.append((at, times, np.intersect1d(parent[np.concatenate(shared)], at) if len(at) and any(map(len, shared)) else at[:0]))
        return index[key]

    out = np.zeros((len(ggraphs), len(gmotifs)), dtype = int)
    for j, (m, pair, chunk) in enumerate(zip(gmotifs, parts, chunks)):
        # the glycan nodes for each residue and linkage a match has to hold, without which there is nothing to count
        need = [fitting(d['string_labels'], d.get('termini', 'flexible'), _has_o(pair[0])) for d in pair[0].nodes.values()] if pair else [np.append(fitting(l, 'flexible', False), fitting(l, 'flexible', True)) for l in chunk]
        if not all(map(len, need)):
            continue
        if pair and all(p is None or len(_roots(p) or ()) == 1 for p in pair):
            at, times, tied = found[subtree(pair[0], _roots(pair[0])[0])]
            if not len(at):
                continue
            out[:, j] = np.bincount(gid[at], times, len(ggraphs))
            check = set(gid[tied].tolist())
            if pair[1] is not None:
                # wherever the residue may be, as subgraph_isomorphism does not always hold the negated part to its position
                anywhere = pair[1].with_attr('termini', dict.fromkeys(pair[1], 'flexible'))
                check |= set(gid[found[subtree(anywhere, _roots(anywhere)[0])][0]].tolist())
            check = [i for i in sorted(check) if out[i, j]]
        else:
            check = sorted(set(range(len(ggraphs))).intersection(*(gid[x].tolist() for x in need)))
        for i in check:
            out[i, j] = len(get_match(m, ggraphs[i])) if isinstance(m, list) else subgraph_isomorphism(ggraphs[i], m, termini_list = termini_list[j] if termini_list else [], count = True)
    return out


def annotate_glycan(
        glycan: str | nx.DiGraph, # IUPAC-condensed glycan sequence or NetworkX graph
        motifs: pd.DataFrame | str | list[str] | None = None, # Motif dataframe (motif_name + motif columns), or motif sequence(s); defaults to motif_list
        termini_list: list = [], # Monosaccharide positions: 'terminal', 'internal', or 'flexible'
        gmotifs: list[GlycanGraph | nx.DiGraph | list] | None = None, # Precalculated motif graphs (or compiled glyco-regexes) for speed
        condense: bool = False # Remove columns with only zeros
) -> pd.DataFrame: # DataFrame with motif counts for the glycan
    "Counts occurrences of known motifs in a glycan structure using subgraph isomorphism"
    if motifs is None:
        motifs = motif_list
    motifs = [motifs] if isinstance(motifs, str) else motifs
    # Check whether termini are specified
    if not termini_list and isinstance(motifs, pd.DataFrame):
        termini_list = list(map(ast.literal_eval, motifs.termini_spec)) if 'termini_spec' in motifs.columns else [
            ['flexible'] * (1 + m.count('(') - m.endswith(')')) for m in motifs.motif]
    if gmotifs is None:
        termini = 'provided' if termini_list else 'ignore'
        partial_glycan_graph = partial(_glycan_graph, termini = termini)
        # r-prefixed rows are glyco-regular expressions, pre-compiled into chunk lists that the counting step tells apart from motif graphs
        gmotifs = [compile_pattern(mo[1:]) if mo.startswith('r') else partial_glycan_graph(mo, termini_list = termini_list[i] if termini_list else None)
                   for i, mo in enumerate(motifs.motif if isinstance(motifs, pd.DataFrame) else motifs)]
    # Count the number of times each motif occurs in a glycan; as in annotate_dataset, a reducing-end alditol is its sugar, its position being what termini specs express
    ggraph = _as_graph(glycan[:-3] if isinstance(glycan, str) and glycan.endswith('-ol') and not _STRUCTURAL_ALDITOL.search(glycan) else glycan, termini = 'calc' if termini_list else 'ignore')
    res = [len(get_match(g, ggraph)) if isinstance(g, list) else
           subgraph_isomorphism(ggraph, g, termini_list = termini_list[i] if termini_list else termini_list,
                                count = True)
           for i, g in enumerate(gmotifs)]
    out = pd.DataFrame(np.array([res], dtype = int),
                       columns = motifs.motif_name if isinstance(motifs, pd.DataFrame) else motifs,
                       index = [glycan] if isinstance(glycan, str) else [graph_to_string(glycan)])
    return out if not condense else out.loc[:, (out != 0).any(axis = 0)]


def _by_size(
        feasibles: set[str] | None = None # Set of potential full topology glycans; defaults to mammalian glycans
) -> dict[int, set[str]]: # Number of nodes : glycans
    "Sorts feasible glycans by size; a reducing-end alditol is its sugar, as in annotate_glycan and annotate_dataset, since 1126 of the mammalian glycans are written as alditols"
    if feasibles is None:
        feasibles = loader.df_species[loader.df_species.Class == "Mammalia"].glycan.values.tolist()
    sizes = defaultdict(set)
    for k in feasibles:
        sizes[2 * k.count('(') + 1].add(k[:-3] if k.endswith('-ol') and not _STRUCTURAL_ALDITOL.search(k) else k)
    return sizes


def _possible_structures(
        ggraph: GlycanGraph, # Glycan with a floating part
        feasibles: dict[int, set[str]], # Potential full topology glycans by size, from _by_size
        termini: str = 'calc' # Whether to calculate terminal/internal positions; options: calc, ignore
) -> list[GlycanGraph]: # Full structures the glycan can be
    "Finds the physiological structures that a glycan with a floating part can be"
    # round-trip through strings so termini are recalculated with the floating bit attached
    tgraphs = [_glycan_graph(graph_to_string(t), termini = termini) for t in _topologies(ggraph, exhaustive = True)]
    if any('anchors' in d for d in ggraph.nodes.values()):
        # anchored bits already enumerate the complete, exact topology set; the feasibles database can only lose information here
        return tgraphs
    # Residues map one to one onto compatible residues, and concrete ones (PTM-wildcarded, as compare_glycans does once either graph has a PTM) only onto equal ones,
    # so a pair in which the concrete residues of one graph do not fit into the residues of the other, if those are all concrete, is ruled out before compare_glycans

    def residues(g):
        if (hit := _RESIDUE_CACHE.get(g, False)) is not False:
            return hit
        if any('anchors' in d for d in g.nodes.values()):
            _RESIDUE_CACHE[g] = None
            return None
        r = [l if LINKAGE_LABEL.match(l) else PTM_REGEX.sub('O', l) for l in _sl(g) if
             not LINKAGE_NODE_PATTERN.match(l)]
        w = build_wildcard_cache(set(r))
        _RESIDUE_CACHE[g] = hit = (Counter(l for l in r if l not in w), any(l in w for l in r))
        return hit

    tres = [residues(t) for t in tgraphs]
    return [g for g in (_glycan_graph(k, termini = 'calc') for size in {len(t) for t in tgraphs} for k in feasibles.get(size, ())) for gr in [residues(g)] if
            any(compare_glycans(t, g) for t, tr in zip(tgraphs, tres) if tr is None or gr is None or
                ((gr[1] or tr[0] <= gr[0]) and (tr[1] or gr[0] <= tr[0])))]


def annotate_glycan_topology_uncertainty(
        glycan: str | nx.DiGraph, # IUPAC-condensed glycan sequence or NetworkX graph
        feasibles: set[str] | None = None, # Set of potential full topology glycans; defaults to mammalian glycans
        motifs: pd.DataFrame | str | list[str] | None = None, # Motif dataframe (motif_name + motif columns), or motif sequence(s); defaults to motif_list
        termini_list: list = [], # Monosaccharide positions: 'terminal', 'internal', or 'flexible'
        gmotifs: list[GlycanGraph | nx.DiGraph | list] | None = None # Precalculated motif graphs (or compiled glyco-regexes) for speed
) -> pd.DataFrame: # DataFrame with motif counts considering topology uncertainty
    "Annotates glycan motifs while handling uncertain topologies by comparing against physiological structures"
    if motifs is None:
        motifs = motif_list
    motifs = [motifs] if isinstance(motifs, str) else motifs
    # Check whether termini are specified
    if not termini_list and isinstance(motifs, pd.DataFrame):
        termini_list = list(map(ast.literal_eval, motifs.termini_spec)) if 'termini_spec' in motifs.columns else [
            ['flexible'] * (1 + m.count('(') - m.endswith(')')) for m in motifs.motif]
    if gmotifs is None:
        termini = 'provided' if termini_list else 'ignore'
        partial_glycan_graph = partial(_glycan_graph, termini = termini)
        # r-prefixed rows are glyco-regular expressions, pre-compiled into chunk lists that the counting step tells apart from motif graphs
        gmotifs = [compile_pattern(mo[1:]) if mo.startswith('r') else partial_glycan_graph(mo, termini_list = termini_list[i] if termini_list else None)
                   for i, mo in enumerate(motifs.motif if isinstance(motifs, pd.DataFrame) else motifs)]
    # Count the number of times each motif occurs in a glycan and, where it does not, on average in its possible structures
    termini = 'calc' if termini_list else 'ignore'
    ggraph = _as_graph(glycan[:-3] if isinstance(glycan, str) and glycan.endswith('-ol') and not _STRUCTURAL_ALDITOL.search(glycan) else glycan, termini = termini)
    counts = _count_motifs([ggraph, *_possible_structures(ggraph, _by_size(feasibles = feasibles), termini = termini)], gmotifs, termini_list = termini_list)
    return pd.DataFrame([np.where(counts[0], counts[0], counts[1:].mean(axis = 0) if len(counts) > 1 else 0)], columns = motifs.motif_name if isinstance(motifs, pd.DataFrame) else motifs,
                       index = [glycan] if isinstance(glycan, str) else [graph_to_string(glycan)], dtype = 'float')


def get_molecular_properties(
        glycan_list: str | list[str], # Glycan(s) in IUPAC-condensed nomenclature
        verbose: bool = False, # Print SMILES not found on PubChem
        placeholder: bool = False, # Return dummy values instead of dropping failed requests
        pubchem: bool = False # Additionally fetch xlogp and complexity, the only two descriptors that cannot be computed from the structure
) -> pd.DataFrame: # DataFrame with molecular parameters
    "Computes molecular properties of glycans from their own SMILES, optionally enriched with the two empirical descriptors only PubChem has"
    from glycowork.motif.smiles import glycan_to_molecule, GlycanSMILESError
    from glycowork.motif.tokenization import calculate_adduct_mass
    VALENCE = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}
    glycan_list = [glycan_list] if isinstance(glycan_list, str) else glycan_list
    # Repeats are computed once and expanded at the end, which keeps the index unique for the placeholder reindex and the PubChem join
    local, keep, unique = {}, [], list(dict.fromkeys(glycan_list))
    for g in unique:
        try:
            mol = glycan_to_molecule(g)
        except (GlycanSMILESError, ValueError, KeyError):
            continue
        graph, order, nb = nx.Graph(), defaultdict(int), defaultdict(list)
        graph.add_nodes_from(range(len(mol.atoms)))
        for i, j, o in mol.bonds:
            order[i] += o
            order[j] += o
            nb[i].append((j, o))
            nb[j].append((i, o))
            graph.add_edge(i, j, order = o)
        # Every atom is written without its hydrogens except the bracketed stereocentres, so the count follows from the standard valence
        hs = {k: max(VALENCE.get(el, 0) - order[k] + ch, 0) for k, (el, ch, _) in enumerate(mol.atoms)}
        elements = Counter(a[0] for a in mol.atoms)
        elements['H'] = sum(hs.values())
        formula = ''.join(f'{e}{elements[e] if elements[e] > 1 else ""}' for e in ('C', 'H', *sorted(elements.keys() - {'C', 'H'})) if elements[e])  # Hill order, so halogens of residues like Gal6F are kept
        carbonyl = {i for i, (el, _, _) in enumerate(mol.atoms) if el == 'C' and any(mol.atoms[j][0] == 'O' and o == 2 for j, o in nb[i])}
        amide = {i for i, (el, _, _) in enumerate(mol.atoms) if el == 'N' and any(j in carbonyl for j, _ in nb[i])}
        # A rotatable bond is an acyclic single bond between two non-terminal heavy atoms, which is exactly a bridge of the molecular graph, minus the amide bond
        rotatable = sum(1 for i, j in nx.bridges(graph) if graph[i][j]['order'] == 1 and graph.degree(i) > 1 and graph.degree(j) > 1
                        and not ({i, j} <= (amide | carbonyl) and (i in amide) != (j in amide)))
        tpsa = sum((23.06 if ch < 0 else 17.07 if any(o == 2 for _, o in nb[i]) else 20.23 if hs[i] else 9.23) if el == 'O'
                   else {0: 3.24, 1: 12.03, 2: 26.02}.get(hs[i], 3.24) if el == 'N' else 0.0
                   for i, (el, ch, _) in enumerate(mol.atoms))  # Ertl's topological polar surface area, over the O and N environments a glycan can present
        # Only the tagged centres are knowable without CIP perception, so the undefined ones an unspecified anomer leaves behind are not reported at all rather than reported as zero
        local[g] = {'molecular_formula': formula, 'molecular_weight': calculate_adduct_mass(formula, mass_value = 'average'),
                    'exact_mass': calculate_adduct_mass(formula), 'monoisotopic_mass': calculate_adduct_mass(formula),
                    'tpsa': round(tpsa, 2), 'h_bond_donor_count': sum(hs[i] for i, (el, _, _) in enumerate(mol.atoms) if el in 'NO'),
                    'h_bond_acceptor_count': sum(1 for i, (el, _, _) in enumerate(mol.atoms) if el == 'O' or (el == 'N' and i not in amide)),
                    'rotatable_bond_count': rotatable, 'charge': sum(a[1] for a in mol.atoms), 'heavy_atom_count': len(mol.atoms),
                    'ring_count': len(mol.rings), 'covalent_unit_count': 1, 'isotope_atom_count': 0,
                    'defined_atom_stereo_count': sum(bool(a[2]) for a in mol.atoms)}
        keep.append(g)
    df_local = pd.DataFrame([local[g] for g in keep], index = keep)
    if not pubchem:
        # Placeholder imputation takes the median over every row, repeats included
        return df_local.reindex([g for g in glycan_list if g in local]) if not placeholder else df_local.reindex(glycan_list).fillna(
            df_local.reindex([g for g in glycan_list if g in local]).median(numeric_only = True))
    try:
        import pubchempy as pcp
    except ImportError:
        raise ImportError("Fetching xlogp and complexity needs pubchempy ('pip install pubchempy'); every other property is already computed locally with pubchem = False.")
    if placeholder:
        dummy = IUPAC_to_SMILES(['Glc'])[0]
        dummy_compound = None
    compounds_list, succeeded_requests, failed_requests = [], [], []
    for s, g in zip(IUPAC_to_SMILES(unique), unique):
        try:
            c = pcp.get_compounds(s, 'smiles')[0]
            if c.cid is None:
                raise ValueError("no PubChem match")
            compounds_list.append(c)
            succeeded_requests.append(g)
        except Exception:
            failed_requests.append(s)
            if placeholder:  # the placeholder row belongs to this glycan, otherwise the index silently stops matching the input
                if dummy_compound is None:
                    dummy_compound = pcp.get_compounds(dummy, 'smiles')[0]
                compounds_list.append(dummy_compound)
                succeeded_requests.append(g)
    if verbose and len(failed_requests) >= 1:
        print('The following SMILES were not found on PubChem:\n')
        print(failed_requests)
    try:
        df = pcp.compounds_to_frame(compounds_list, properties = ['xlogp', 'complexity'])
        df = df.reset_index(drop = True)
        df.index = succeeded_requests
    except (KeyError, ValueError) as e:
        if verbose:
            print(f'PubChem API returned incomplete data: {e}')
        df = pd.DataFrame(index = succeeded_requests)
    # The locally derived columns are exact, so they win wherever both sources have an opinion, and they also carry the rows PubChem lost
    df = df.drop(columns = [c for c in df.columns if c in df_local.columns], errors = 'ignore')
    return df_local.join(df, how = 'outer' if placeholder else 'left').reindex(
        [g for g in glycan_list if g in df_local.index or g in df.index])


def get_size_branching_features(
        glycans: str | list[str],  # Glycan(s) in IUPAC-condensed nomenclature
        n_bins: int = 3  # Number of bins/features to create for size and branching level; 0 for the raw counts
) -> pd.DataFrame:  # Glycans x one-hot Size_<bin> and Branch_<bin> columns, or Size and Branching counts if n_bins = 0
    "Generate binned features for glycan size (parentheses count) and branching (bracket count)"
    glycans = [glycans] if isinstance(glycans, str) else glycans
    # Calculate size and branching for each glycan
    sizes = [glycan.count('(') + 1 for glycan in glycans]
    branchings = [glycan.count('[') for glycan in glycans]
    if n_bins == 0:
        return pd.DataFrame({'Size': sizes, 'Branching': branchings}, index = glycans)

    # Helper function to create bin edges and labels
    def create_bins(values: list[int], n_bins: int) -> tuple[list[float], list[str]]:
        min_val, max_val = min(values), max(values)
        # Never more bins than integers in range, so none is empty; a bin holds the integers from the ceiling of its left edge up to below its right edge, which is what np.digitize puts there
        edges = list(np.linspace(min_val - 0.5, max_val + 0.5, min(n_bins, max_val - min_val + 1) + 1))
        bounds = [(int(np.ceil(edges[i])), int(np.ceil(edges[i + 1])) - 1) for i in range(len(edges) - 1)]
        return edges, [f"{lo}" if lo == hi else f"{lo} - {hi}" for lo, hi in bounds]

    # Create bins for size and branching
    size_edges, size_labels = create_bins(sizes, n_bins)
    branch_edges, branch_labels = create_bins(branchings, n_bins)
    # Assign values to bins
    size_bins, branch_bins = np.digitize(sizes, size_edges) - 1, np.digitize(branchings, branch_edges) - 1
    rows = np.arange(len(glycans))
    size_arr, branch_arr = np.zeros((len(glycans), len(size_labels)), dtype = int), np.zeros((len(glycans), len(branch_labels)), dtype = int)
    ok_s, ok_b = size_bins < len(size_labels), branch_bins < len(branch_labels)
    size_arr[rows[ok_s], size_bins[ok_s]] = 1
    branch_arr[rows[ok_b], branch_bins[ok_b]] = 1
    # Combine size and branching features
    return pd.concat([pd.DataFrame(size_arr, index = glycans, columns = [f"Size_{label}" for label in size_labels]),
                      pd.DataFrame(branch_arr, index = glycans, columns = [f"Branch_{label}" for label in branch_labels])], axis = 1)


def _annotate_chunk(
        glycans: list[str], # Some of the glycans of the dataset
        **kwargs # Arguments of annotate_dataset
) -> pd.DataFrame: # Their annotation
    "annotate_dataset for one worker process; malformed glycans raise here, as the calling process rescues the whole dataset at once"
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # unknown glycoletters in a glyco-regex, which the calling process has already warned about
        return annotate_dataset.__wrapped__(glycans, **kwargs)


def _annotate_parallel(
        glycans: list[str], # Unique glycans
        n_jobs: int, # Number of worker processes
        **kwargs # Arguments of annotate_dataset, with only the feature sets known and custom, which treat each glycan on its own
) -> pd.DataFrame: # Same DataFrame as from annotate_dataset
    "Counts the known and custom motifs of a dataset in several processes"
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    chunks = [glycans[i:i + _CHUNK_SIZE] for i in range(0, len(glycans), _CHUNK_SIZE)]
    with ProcessPoolExecutor(min(n_jobs, len(chunks), 61), mp_context = get_context('spawn')) as pool:  # Windows allows at most 61 workers
        # A spawned worker first re-runs the script it was started from, with all of its imports and data (1.3 GB per worker if that is glycowork.ml and df_glycan, instead of 0.1 GB);
        # annotation needs none of it, so the workers, which all start while map submits the chunks, are shown an empty script
        with _MAIN_LOCK:
            main, threads = sys.modules['__main__'], os.environ.get('OPENBLAS_NUM_THREADS')
            sys.modules['__main__'] = ModuleType('__main__')
            os.environ['OPENBLAS_NUM_THREADS'] = '1'  # inherited by the workers; on Windows, OpenBLAS otherwise reserves 0.7 GB in each of them for threads that counting motifs does not use
            try:
                parts = pool.map(partial(_annotate_chunk, **kwargs), chunks)
            finally:
                sys.modules['__main__'] = main
                if threads is None:
                    del os.environ['OPENBLAS_NUM_THREADS']
                else:
                    os.environ['OPENBLAS_NUM_THREADS'] = threads
        return pd.concat(parts)


@rescue_glycans
def annotate_dataset(
        glycans: str | list[str],  # Glycan(s) in IUPAC-condensed nomenclature
        motifs: pd.DataFrame | None = None,  # Motif dataframe (name + sequence); defaults to motif_list
        feature_set: str | list[str] = ['known'], # Feature types to analyze: known, graph, exhaustive, terminal(1-3), custom, chemical, size_branch
        termini_list: list = [], # Monosaccharide positions: 'terminal', 'internal', or 'flexible'
        condense: bool = False, # Remove columns with only zeros
        custom_motifs: str | list[str] = [], # Custom motifs (sequences, r-prefixed glyco-regexes, or motif_list names) when using 'custom' feature set; columns keep these labels
        n_jobs: int = 1 # Number of processes that count known and custom motifs, -1 for one per CPU core; datasets below a few thousand glycans always use one, which is faster
) -> pd.DataFrame: # DataFrame mapping glycans to motif counts and other features
    "Comprehensive glycan annotation combining multiple feature types: structural motifs, graph properties, terminal sequences"
    glycans = [glycans] if isinstance(glycans, str) else glycans
    if glycans is None or isinstance(glycans, dict) or not len(glycans):
        # an empty list failed in pandas ('Shape of passed values is (0, 1)'), and a composition dict was annotated as the glycans 'Hex', 'HexNAc', ...
        raise ValueError(f"annotate_dataset needs one or more glycans as strings, got {glycans!r:.80}; a composition is passed as a string such as 'H5N4F1'.")
    if any(k in ''.join(glycans) for k in (';', 'β', 'α', 'RES', '=')):
        raise Exception
    # Repeated sequences, common in glycomics tables, have identical rows, so each is annotated once and the rows are expanded at the end
    all_glycans, unique = glycans, list(dict.fromkeys(glycans))
    # Reducing-end position is expressed through termini specs, not through the residue label; deduplicating first keeps a glycan and its alditol apart, whose chemical features differ
    glycans = [g[:-3] if g.endswith('-ol') and not _STRUCTURAL_ALDITOL.search(g) else g for g in unique]
    if isinstance(feature_set, str):
        feature_set = [feature_set]
    custom_motifs = ([custom_motifs] if isinstance(custom_motifs, str) else custom_motifs) if 'custom' in feature_set else []
    valid_features = {'known', 'graph', 'terminal', 'terminal1', 'terminal2', 'terminal3', 'custom', 'chemical',
                      'exhaustive', 'size_branch'}
    if invalid_features := set(feature_set) - valid_features:
        raise ValueError(
            f"Unrecognized feature(s) {', '.join(sorted(invalid_features))}; choose from {', '.join(sorted(valid_features))}.")
    if n_jobs != -1 and n_jobs < 1:
        raise ValueError(f"n_jobs has to be a positive number of processes or -1 for one per CPU core, got {n_jobs}.")
    n_jobs = os.cpu_count() or 1 if n_jobs == -1 else n_jobs
    if motifs is None:
        motifs = motif_list
    # Checks whether termini information is provided
    if not termini_list:
        termini_list = list(map(ast.literal_eval, motifs.termini_spec)) if 'termini_spec' in motifs.columns else [
            ['flexible'] * (1 + m.count('(') - m.endswith(')')) for m in motifs.motif]
    shopping_cart = []
    # Custom motifs are counted alongside the known ones, under the label they were given; a motif name is as valid an input here as it is in GlycoDraw or glyco_filter, and its termini spec is half of what the name means, so it is counted with it, while sequences stay position-agnostic
    resolved = [resolve_motif_name(m) or (m, []) for m in custom_motifs]
    if unknown := [m for m, (seq, _) in zip(custom_motifs, resolved) if '(' not in seq and not seq.startswith('r') and seq not in lib]:
        raise ValueError(f"Custom motif(s) {unknown} are neither motif_list names nor glycan sequences.")
    names = [*(motifs.motif_name if 'known' in feature_set else []), *custom_motifs]
    seqs = [*(motifs.motif if 'known' in feature_set else []), *(seq for seq, _ in resolved)]
    specs = [*(termini_list if 'known' in feature_set else []), *(list(sp) if sp or seq.startswith('r') else ['flexible'] * (1 + seq.count('(') - seq.endswith(')')) for seq, sp in resolved)]
    if names:
        # r-prefixed rows are glyco-regular expressions, pre-compiled into chunk lists that the counting step tells apart from motif graphs
        gmotifs = [compile_pattern(mo[1:]) if mo.startswith('r') else _glycan_graph(mo, termini = 'provided', termini_list = t) for mo, t in zip(seqs, specs)]
    if names and n_jobs > 1 and sum(20 if '{' in g else 1 for g in unique) >= _MIN_PARALLEL:
        shopping_cart.append(_annotate_parallel(unique, n_jobs, motifs = motifs, feature_set = [f for f in ('known', 'custom') if f in feature_set],
                                                termini_list = termini_list, custom_motifs = custom_motifs).set_axis(glycans))
    elif names:
        # A glycan with a floating part takes the average over its possible structures for every motif it does not hold as it is; these are counted along, each once
        ggraphs = [_glycan_graph(g, termini = 'calc') for g in glycans]
        sizes = _by_size() if any(g.count('{') == 1 for g in glycans) else {}
        possibles = {i: _possible_structures(ggraphs[i], sizes) for i, g in enumerate(glycans) if g.count('{') == 1}
        at = {}
        for g in unwrap(possibles.values()):
            at.setdefault(g, len(glycans) + len(at))
        counts = _count_motifs([*ggraphs, *at], gmotifs, termini_list = specs)
        rows = counts[:len(glycans)].astype(float if possibles else int)
        for i, structures in possibles.items():
            if structures:
                rows[i] = np.where(rows[i], rows[i], counts[[at[g] for g in structures]].mean(axis = 0))
        shopping_cart.append(pd.DataFrame(rows, columns = pd.Index(names, name = 'motif_name'), index = glycans))
    if 'graph' in feature_set:
        # Calculates graph features of each glycan
        shopping_cart.append(pd.DataFrame(list(map(_glycan_features, glycans)), index = glycans))
    if 'exhaustive' in feature_set:
        # Counts disaccharides and monosaccharides in each glycan
        temp = get_k_saccharides(glycans, size = 2, up_to = True)
        temp.index = glycans
        shopping_cart.append(temp)
    if 'chemical' in feature_set:
        # Computed on the sequences as given, since an alditol carries two more hydrogens; placeholder imputation takes the median over every row, repeats included
        shopping_cart.append(get_molecular_properties(all_glycans, placeholder = True).select_dtypes('number')[~pd.Index(all_glycans).duplicated()].set_axis(glycans))
    if any(t in feature_set for t in ('terminal', 'terminal1', 'terminal2', 'terminal3')):
        bag1, bag2, bag3 = [], [], []
        if 'terminal' in feature_set or 'terminal1' in feature_set:
            bag1 = list(map(get_terminal_structures, glycans))
        if 'terminal2' in feature_set:
            bag2 = [get_terminal_structures(glycan, size = 2) for glycan in glycans]
        if 'terminal3' in feature_set:
            bag3 = [get_terminal_structures(glycan, size = 3) for glycan in glycans]
        bags = [b for b in [bag1, bag2, bag3] if b]
        bag = [sum(items, []) for items in zip(*bags)] if bags else []
        potentials = get_minimal_ksaccharide_ambiguity(glycans, motifs = list(set(unwrap(bag))))
        new_additions = sorted(set(list(potentials.keys()) + list(potentials.values())))
        # These were seeded from non-reducing ends, so demand that position when counting; without it Terminal_ columns silently count internal occurrences too
        specs = {m: ['terminal'] + ['flexible'] * (m.count('(') - (1 if m.endswith(')') else 0)) for m in new_additions}
        gmotifs_terminal = [_glycan_graph(m, termini = 'provided', termini_list = specs[m]) for m in new_additions]
        ggraphs = [_glycan_graph(g, termini = 'calc') for g in glycans]
        counts_dict = dict(zip(new_additions, _count_motifs(ggraphs, gmotifs_terminal, termini_list = [specs[m] for m in new_additions]).T.tolist()))
        sia_motifs = {k for k in counts_dict if 'Sia' in k and 'Neu5Ac' not in k and 'Neu5Gc' not in k}
        specific_vals = {tuple(v) for k, v in counts_dict.items() if k not in sia_motifs}
        counts_dict = {k: v for k, v in counts_dict.items() if k not in sia_motifs or tuple(v) not in specific_vals}
        bag_out = pd.DataFrame(counts_dict).fillna(0).astype(int)
        bag_out.index = glycans
        bag_out.columns = ['Terminal_' + c for c in bag_out.columns]
        shopping_cart.append(bag_out)
    if 'size_branch' in feature_set:
        shopping_cart.append(get_size_branching_features(glycans))
    temp = pd.concat(shopping_cart, axis = 1)
    temp = temp.loc[:, ~temp.columns.duplicated()]
    if len(unique) < len(all_glycans):
        temp = temp.iloc[list(map({g: i for i, g in enumerate(unique)}.get, all_glycans))]
    temp.index = all_glycans  # rows were built from the de-reduced sequences but must come back keyed on what the caller passed in, or downstream index alignment silently drops everything
    return temp.loc[:, (temp != 0).any(axis = 0)] if condense else temp


def get_motif_dag(
        motifs: list[str], # Motif labels as produced by annotate_dataset/quantify_motifs, optionally per glycosite as protein_site_motif
        abundances: pd.DataFrame | None = None, # Motifs x samples abundances, a prefilter for containment when carriers is not given (not needed for per-glycosite motifs)
        carriers: pd.DataFrame | None = None # Glycans x motifs counts of the measured structures; a child's carriers must all carry the parent, which makes the graph independent of samples and labels
) -> nx.DiGraph: # Transitively reduced containment DAG; edge parent -> child means parent is a substructure of child
    "Builds the containment DAG of a motif set, in which a parent motif is a substructure of each of its children; per-glycosite motifs are only ordered within their glycosite"
    if any(GLYCOFORM_ID.fullmatch(str(m)) for m in motifs):
        # Containment is decided once between the distinct motifs and holds at every glycosite carrying both; the closure keeps a relation whose intermediate motif is missing at a site
        split = [split_glycoform_id(m) if GLYCOFORM_ID.fullmatch(str(m)) else ('', m) for m in motifs]
        closure = nx.transitive_closure_dag(get_motif_dag(list(dict.fromkeys(b for _, b in split)), carriers = carriers))
        by_site = {}
        for m, (site, b) in zip(motifs, split):
            if b in closure:
                by_site.setdefault(site, []).append((m, b))
        dag = nx.DiGraph()
        dag.add_nodes_from(m for members in by_site.values() for m, _ in members)
        dag.add_edges_from((p, c) for members in by_site.values() for p, bp in members for c, bc in members if closure.has_edge(bp, bc))
        tr = nx.transitive_reduction(dag)
        dag.remove_edges_from([e for e in dag.edges() if not tr.has_edge(*e)])
        return dag
    pat, tgt, spec, amb, regexy = {}, {}, {}, {}, set()
    for m in motifs:
        s, sp = _motif_sequence(m)
        if s.startswith('r'):
            # A glyco-regex has no motif graph, but every match must contain its mandatory single-alternative chunks, so the largest of those stands in for it
            cands = [c['motifs'][0] for c in map(compile_component, compile_pattern(s)) if
                     c['min'] and not c['absent'] and len(c['motifs']) == 1]
            if not cands:
                continue
            s = max(cands, key = lambda x: x.count('('))
            sp = ['flexible'] * (1 + s.count('(') - (1 if s.endswith(')') else 0))
            regexy.add(m)
        try:
            pat[m] = _glycan_graph(s, termini = 'provided', termini_list = sp)
        except Exception:
            continue  # non-structural features (graph/chemical/size_branch) have no place in the DAG
        sp = expand_termini_list(s, sp)
        t = _glycan_graph(s)
        # A host may attach anything at c's open ends, so only what c itself pins down is provable: a node carrying something above it inside c is internal, an open end is what c declares or else genuinely unknown
        t = t.with_attr('termini', {n: 'internal' if (t.succ[n] and t.pred[n]) else (sp[n] if sp[n] != 'flexible' else 'unknown') for n in t})
        tgt[m], spec[m] = t, sp
        amb[m] = _motif_ambiguity(m)
    cols = list(pat)
    dag = nx.DiGraph()
    dag.add_nodes_from(cols)
    A = abundances.loc[cols].values if abundances is not None else None
    # Node matching is symmetric for wildcards, so Neu5Ac 'contains' Sia(a2-3)Gal as labels; only structures can refute that, and only fully resolved ones can testify (a HexNAc counts toward GlcNAc(b1-3)Gal but not toward GlcNAc)
    resolved = [] if carriers is None else [g for g in dict.fromkeys(carriers.index) if '{' not in str(g) and not is_composition(str(g)) and not _WILDCARD_RE.search(str(g)) and not re.search(r'[A-Za-z\d]O[A-Z]', str(g))]
    C = carriers.loc[resolved].groupby(level = 0).first().reindex(columns = cols, fill_value = 0).values.T > 0 if resolved else None
    for i, p in enumerate(cols):
        if p in regexy:
            continue  # a glyco-regex only stands for the backbone every match must contain, which proves what contains it but never what it contains
        # Every carrier of a child carries the parent. Count-weighted abundance need not dominate (one Man can carry two GlcNAc(b1-2/4/6)Man), so abundance only stands in when no structures are given
        dom = ~(C & ~C[i]).any(axis = 1) if C is not None else (A <= A[i] + 1e-9).all(axis = 1) if A is not None else np.ones(len(cols), dtype = bool)
        for j, c in enumerate(cols):
            if i == j or not dom[j] or len(pat[p]) > len(tgt[c]) or not subgraph_isomorphism(tgt[c], pat[p], termini_list = spec[p]):
                continue
            if len(pat[p]) == len(tgt[c]) and c not in regexy and (amb[p], i) < (amb[c], j) and subgraph_isomorphism(tgt[p], pat[c],
                                                                                                 termini_list = spec[
                                                                                                     c]):
                continue  # mutually isomorphic labels: the wildcard form matches strictly more structures and so is the ancestor, leaving the specific form as the descendant; the positional fallback makes the order total and the DAG acyclic
            dag.add_edge(p, c)
    # networkx adds each node's reduced out-edges from a set, i.e., in string-hash order, which made every successor-ordered statistic downstream (e.g., Redistribution p-val) change between interpreter runs; pruning dag itself keeps its insertion order
    tr = nx.transitive_reduction(dag)
    dag.remove_edges_from([e for e in dag.edges() if not tr.has_edge(*e)])
    return dag


def get_composition_dag(
        compositions: list[str], # Composition or IUPAC-condensed labels, optionally prefixed as protein_site_composition
        abundances: pd.DataFrame | None = None # Glycoforms x samples abundances, used as an exact prefilter for containment
) -> nx.DiGraph: # Transitively reduced containment DAG; edge parent -> child means parent is contained in child
    "Builds the containment DAG of a glycoform set, ordering parts by substructure containment where sequences are given and by component-wise composition dominance otherwise"
    from glycowork.motif.tokenization import glycan_to_composition
    comp, site, struct = {}, {}, {}
    for c in compositions:
        pre, _, tail = str(c).rpartition('_')  # glycoproteomics indices carry a protein_site prefix
        if is_composition(tail):
            try:
                comp[c], site[c] = canonicalize_composition(tail), pre
            except Exception:
                continue  # labels that do not parse as a composition have no place in the DAG
        else:
            try:
                cc = glycan_to_composition(tail)  # canonicalize_composition does not raise on a sequence, it returns a nonsense residue vector, so sequences have to be routed here before it is ever called on them
                if not cc:
                    continue  # an unmappable glycoletter comes back as {}, not as an exception, and an all-zero row is dominated by every composition and would become the ancestor of the whole block
                comp[c], struct[c], site[c] = cc, _glycan_graph(tail), pre
            except Exception:
                continue
    cols = list(site)
    residues = sorted({r for d in comp.values() for r in d})
    V = np.array([[comp.get(c, {}).get(r, 0) for r in residues] for c in cols])
    A = abundances.loc[cols].values if abundances is not None else None
    dag = nx.DiGraph()
    dag.add_nodes_from(cols)
    blocks, contained = {}, {}
    for i, c in enumerate(cols):
        blocks.setdefault(site[c], []).append(i)
    for members in blocks.values():
        # glycoforms of different glycosites are separate compositional systems and never contain one another, so containment is decided one site block at a time and never across the full n^2
        m = np.array(members)
        # composition dominance is only a necessary condition for containment, so where sequences are known the real relation is used: it keeps Man5 out of the ancestry of complex glycoforms, whose alpha1-2 mannoses are trimmed rather than extended
        le = (V[m][:, None, :] <= V[m][None, :, :]).all(2)
        for i, j in zip(*np.nonzero(le)):
            # decided per pair rather than per block, so one composition-only label no longer costs every sequence at its glycosite the real containment relation
            if i != j and cols[m[i]] in struct and cols[m[j]] in struct:
                # the same two structures meet at many glycosites, and whether one contains the other depends only on their sequences
                key = (str(cols[m[j]]).rpartition('_')[2], str(cols[m[i]]).rpartition('_')[2])
                if key not in contained:
                    contained[key] = subgraph_isomorphism(struct[cols[m[j]]], struct[cols[m[i]]])
                le[i, j] = contained[key]
        # equal parts are ordered by position, which makes the order total and the DAG acyclic
        M = le & (~le.T | (m[:, None] < m[None, :]))
        if A is not None:
            # p contained in c implies every glycoform counted toward c is counted toward p, hence abundance dominance is a necessary condition and an exact prefilter
            a = A[m]
            seen_both = ~np.isnan(a)[None, :, :] & ~np.isnan(a)[:, None, :]
            M &= np.where(seen_both, a[None, :, :] <= a[:, None, :] + 1e-9, True).all(
                2)  # a sample in which a part was never measured is no evidence against dominance; comparing against NaN silently deletes every edge at any glycosite that is not observed everywhere
        np.fill_diagonal(M, False)
        dag.add_edges_from((cols[m[i]], cols[m[j]]) for i, j in zip(*np.nonzero(M)))
    # networkx adds each node's reduced out-edges from a set, i.e., in string-hash order, which made every successor-ordered statistic downstream (e.g., Redistribution p-val) change between interpreter runs; pruning dag itself keeps its insertion order
    tr = nx.transitive_reduction(dag)
    dag.remove_edges_from([e for e in dag.edges() if not tr.has_edge(*e)])
    return dag


def deduplicate_motifs(
        df: pd.DataFrame # DataFrame with glycan motifs as rows, samples as columns
) -> pd.DataFrame: # DataFrame with redundant motifs removed
    "Removes redundant motif entries from glycan abundance data while preserving the most informative labels"
    # Keep the least ambiguous label per group of identical rows; wildcards are longer than the specifics they abstract, so length only ever breaks ties between equally specific labels
    ranks = [_motif_ambiguity(m) for m in df.index]
    # Grouped on positional column labels, since a repeated label (e.g., an annotated glycan list with duplicates) makes a label-based grouper ambiguous
    grouper = df.set_axis(range(df.shape[1]), axis = 1)
    grouper['_original_position'] = range(len(df))
    keep = [g['_original_position'].iloc[min(range(len(g)), key = lambda k: ranks[g['_original_position'].iloc[k]])]
            for _, g in grouper.groupby(list(grouper.columns[:-1]), sort = False, dropna = False)]
    return df.iloc[keep]


@lru_cache(maxsize = 200000)
def _motif_occurrences(glycan: str, # glycan sequence
                       motif: str # motif label, as in annotate_dataset
                       ) -> tuple[frozenset, ...]: # the nodes of each occurrence of the motif in the glycan
    "Where a motif occurs in a glycan, which only depends on the two of them and is asked again for every comparison of the same table"
    s, sp = _motif_sequence(motif)
    glycan = glycan[:-3] if glycan.endswith('-ol') and not _STRUCTURAL_ALDITOL.search(glycan) else glycan  # counted as annotate_dataset counts it: a reducing-end alditol is its sugar
    return () if s.startswith('r') else tuple(frozenset(k) for k in subgraph_isomorphism(_glycan_graph(glycan), s, termini_list = sp, return_matches = True)[1])


@lru_cache(maxsize = 64)
def _cached_annotation(glycans: tuple[str, ...], # glycan sequences or compositions
                       feature_set: tuple[str, ...], # feature types, as in annotate_dataset
                       custom_motifs: tuple[str, ...] # custom motifs, as in annotate_dataset
                       ) -> pd.DataFrame: # condensed annotation of the glycans, not to be changed in place
    "annotate_dataset for quantify_motifs, as a table's annotation does not change with its abundances or with which samples are compared"
    return annotate_dataset(list(glycans), feature_set = list(feature_set), condense = True, custom_motifs = list(custom_motifs))


def get_motif_atoms(
        dag: nx.DiGraph, # Containment DAG of the motifs in counts
        counts: pd.DataFrame # Glycans x motifs occurrence counts, as from annotate_dataset
) -> dict[str, tuple[list[tuple[str, ...]], np.ndarray]]: # Parent motif to (atoms named by the children covering them, () being the part outside every child; atoms x glycans counts)
    "Splits every occurrence of a parent motif by which children cover it, so that overlapping children, and children holding several occurrences of their parent, still partition the parent exactly: the atoms of a parent sum to its counts in every glycan"
    W, glycans, out = {m: counts[m].to_numpy(dtype = float) for m in counts.columns if m in dag}, counts.index.tolist(), {}
    for p in [m for m in dag if m in W and dag.out_degree(m)]:
        kids, bins = [c for c in dag.successors(p) if c in W], {}
        for gi in np.flatnonzero(W[p] > 0):
            carrying = tuple(c for c in kids if W[c][gi] > 0)
            found = _motif_occurrences(glycans[gi], p) if carrying and W[p][gi] > 1 else ()
            if not found:
                # one occurrence sits inside every child the glycan carries; a composition has no child contexts and a glyco-regex child stands for the whole glycan. Children carried only in part (a floating substituent gives counts below 1) cover no more of the parent than their counts add up to, and the rest is the parent's own context
                covered = W[p][gi] if any(W[c][gi] >= 1 for c in carrying) else min(W[p][gi], sum(W[c][gi] for c in carrying))
                bins.setdefault(carrying, np.zeros(len(glycans)))[gi] += covered
                if covered < W[p][gi]:
                    bins.setdefault((), np.zeros(len(glycans)))[gi] += W[p][gi] - covered
                continue
            covers = {c: _motif_occurrences(glycans[gi], c) for c in carrying}
            for occ in found:
                key = tuple(c for c in carrying if not covers[c] or any(occ <= k for k in covers[c]))
                bins.setdefault(key, np.zeros(len(glycans)))[gi] += W[p][gi] / len(found)
        if bins:
            out[p] = (list(bins), np.vstack(list(bins.values())))
    return out


def get_composition_atoms(
        dag: nx.DiGraph # Containment DAG of glycoforms, from get_composition_dag
) -> dict[str, tuple[list[tuple[str, ...]], list[list[str]]]]: # Parent glycoform to (atoms named by the children covering them, () being the glycoform itself; the glycoforms in each atom)
    "Splits the glycoforms at or above a parent by which children they sit at or above, so that a parent's cumulative abundance partitions exactly: its own part is its measured abundance, the rest is what it was extended to"
    out, order = {}, {m: i for i, m in enumerate(dag)}
    for p in [m for m in dag if dag.out_degree(m)]:
        kids, bins = list(dag.successors(p)), {}
        above = {c: nx.descendants(dag, c) | {c} for c in kids}
        for q in [p, *sorted(nx.descendants(dag, p), key = order.get)]:  # a set's iteration order changes between interpreters, and the first part is the reference of the balances
            bins.setdefault(tuple(c for c in kids if q in above[c]), []).append(q)
        out[p] = (list(bins), list(bins.values()))
    return out


def quantify_motifs(
        df: pd.DataFrame | str | Path, # DataFrame, filepath, or shipped dataset name, with samples as columns, abundances as values
        glycans: list[str] | None = None, # List of IUPAC-condensed glycan sequences or compositions, or glycoproteomics glycoforms as protein_site_glycan; auto-detected from the first column, or the index, if None
        feature_set: str | list[str] = ['known', 'exhaustive'], # Feature types to analyze: known, graph, exhaustive, terminal(1-3), custom, chemical, size_branch
        custom_motifs: str | list[str] = [], # Custom motifs (sequences, r-prefixed glyco-regexes, or motif_list names) when using 'custom' feature set
        remove_redundant: bool = True,  # Remove redundant motifs via deduplicate_motifs
        return_counts: bool = False  # Also return the glycans x motifs occurrence counts the abundances were weighted with
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:  # DataFrame with motif abundances (motifs as rows, samples as columns); for glycoforms, one row per glycosite and motif as protein_site_motif
    "Extracts and quantifies motif abundances from glycan abundance data by weighting motif occurrences; glycoproteomics glycoforms are quantified per glycosite"
    if not isinstance(df, pd.DataFrame):
        from glycowork.glycan_data.data_entry import read_abundances
        df = read_abundances(df)
    if glycans is None:
        if pd.api.types.is_string_dtype(df.iloc[:, 0]):
            glycans = df.iloc[:, 0].tolist()
            df = df.iloc[:, 1:]
        elif len(df) and isinstance(df.index[0], str):
            glycans = df.index.tolist()  # glycans held in the index, as after set_index('glycan')
        else:
            raise ValueError("glycans must be provided if the first column is not glycan strings")
    # Glycoforms of one glycosite compete for that site only, so a motif is summed per site instead of over the whole run; before, protein_site_glycan labels were annotated as one unknown monosaccharide each and came back unchanged as 'motifs'
    sites = [split_glycoform_id(g) for g in glycans] if len(glycans) and all(GLYCOFORM_ID.fullmatch(str(g)) for g in glycans) else None
    names = [g for _, g in sites] if sites else glycans
    feature_set = [feature_set] if isinstance(feature_set, str) else feature_set
    # Compositions have no structure, so their motifs are their monosaccharides, which only 'exhaustive' counts; without it, motifs = True on composition glycoforms ended in 'No glycosite has two or more glycoforms'
    if 'exhaustive' not in feature_set and all(is_composition(g) for g in names):
        warnings.warn("Compositions carry no structural motifs, so their monosaccharides (feature_set 'exhaustive') are quantified as well.")
        feature_set = [*feature_set, 'exhaustive']
    # Motif extraction
    df_motif = _cached_annotation(tuple(names), tuple(feature_set), (custom_motifs,) if isinstance(custom_motifs, str) else tuple(custom_motifs)).copy()
    collect_dic = {}
    df = df.T
    log2 = (df.select_dtypes(include = 'number') < 0).any().any()
    if sites:
        X, W = df.to_numpy(dtype = float), df_motif.to_numpy(dtype = float)
        X = np.power(2, X) if log2 else X
        site_of = pd.Series([s for s, _ in sites])
        vals, labels, owner = [], [], []
        for site, idx in site_of.groupby(site_of, sort = False).indices.items():
            cols = np.flatnonzero((W[idx] > 0).any(axis = 0))
            v = np.nan_to_num(X[:, idx]) @ W[np.ix_(idx, cols)]
            seen = ~np.isnan(X[:, idx]).all(axis = 1, keepdims = True)  # per site, not per motif: a measured site without any carrier of the motif has it at 0
            vals.append(np.where(seen, np.log2(np.where(seen, v, 1)) if log2 else v, np.nan).T)  # a site never measured in a sample has no motif abundance there either, not a zero
            labels.extend(df_motif.columns[cols])
            owner.extend([site] * len(cols))
        out = pd.DataFrame(np.vstack(vals) if vals else np.empty((0, len(df))), index = labels, columns = df.index).assign(_site = owner)
        out = deduplicate_motifs(out) if remove_redundant else out  # the site column is part of the grouping key, so only identical motifs of the same site are merged
        out = out.set_axis([f'{s}_{m}' for s, m in zip(out['_site'], out.index)]).drop(columns = '_site')
        return (out, df_motif) if return_counts else out
    # Motif quantification
    for col in df_motif.columns:
        indices = [i for i, x in enumerate(df_motif[col]) if x > 0]
        temp = df.iloc[:, indices]
        temp.columns = range(temp.columns.size)
        weights = df_motif[col].iloc[indices].reset_index(drop = True)
        if log2:
            linear_values = np.power(2, temp)
            collect_dic[col] = np.log2((linear_values * weights).sum(axis = 1))
        else:
            collect_dic[col] = (temp * weights).sum(axis = 1)
    df = pd.DataFrame(collect_dic).T
    df = df if not remove_redundant else deduplicate_motifs(df)
    return (df, df_motif) if return_counts else df


def quantify_dag_steps(
        M: pd.DataFrame, # Motifs x samples abundances, as returned by quantify_motifs
        min_share: float = 1e-3, # Minimum median share of a sample's total motif signal; rarer motifs are dropped before the DAG is built
        verbose: bool = False # Print which motifs and features were dropped
) -> pd.DataFrame: # Features x samples; each row is a motif's log2 ratio to its tightest containment parent, or to the sample total for DAG roots
    "Re-expresses motif abundances as biosynthetic step yields along the motif containment DAG, which are non-redundant and scale-free and so need no log-ratio transformation"
    # Motifs at trace level carry six log2 units of detection noise once logged, which swamps real steps spanning tenths of a unit, so they are dropped before the DAG and their edges never exist
    share = M.div(M.sum(axis = 0), axis = 1)
    kept = share.index[share.median(axis = 1) >= min_share]
    if verbose and len(kept) < len(M):
        print(f"  {len(M) - len(kept)} trace motifs below {min_share:.0e} median share dropped: "
              f"{', '.join(sorted(set(M.index) - set(kept))[:6])}{' ...' if len(M) - len(kept) > 6 else ''}")
    M = M.loc[kept]
    # Non-structural features (graph, chemical, size_branch) have no containment relation, so get_motif_dag gives them no node and they drop out here
    dag = get_motif_dag(M.index.tolist(), abundances = M)
    # 0.65 x the smallest nonzero value: multiplicative replacement for continuous compositional data (Martin-Fernandez et al. 2003)
    A = M + 0.65 * float(M.values[M.values > 0].min())
    total = M.sum(axis = 0).values
    R = pd.DataFrame({m: np.log2(A.loc[m].values / A.loc[list(dag.predecessors(m))].min(axis = 0).values) if dag.in_degree(m) else np.log2(A.loc[m].values / total)
                      for m in dag.nodes()}, index = M.columns).T
    n_raw = len(R)
    # Relative, not absolute: an edge like Terminal_Neu5Ac(a2-3) -> Neu5Ac(a2-3)Gal is structurally empty (every terminal a2-3 sits on a Gal) but one sample deviating by 0.02 defeats a fixed floor
    sd = R.std(axis = 1)
    R = R.loc[sd >= 0.01 * sd.median()].drop_duplicates()
    if verbose:
        n_roots = sum(1 for m in dag.nodes() if not dag.in_degree(m))
        print(f"  {len(R)} DAG features from {len(M)} motifs "
              f"({len(dag) - n_roots} conditional yields + {n_roots} roots, {n_raw - len(R)} constant or duplicated)")
    return R


def count_unique_subgraphs_of_size_k(
        graph: GlycanGraph | nx.DiGraph, # Graph of a glycan
        size: int = 2, # Number of monosaccharides per subgraph
        terminal: bool = False # Only count terminal subgraphs
) -> dict[str, float]: # Dictionary mapping k-saccharide sequences to counts
    "Identifies and counts unique connected subgraphs of specified size from glycan structure"
    target_size, graph = size * 2 - 1, _slim(graph)
    successor_dict = graph.succ
    is_mono = {n: not LINKAGE_NODE_PATTERN.match(d.get('string_labels', '')) for n, d in graph.nodes.items()}
    k_subgraphs, processed = [], set()
    terminal_lookup = {n: not graph.succ[n] for n in graph} if terminal else {}
    for node in sorted(graph.nodes, reverse = True):
        queue = deque([(tuple([node]), 1 if is_mono[node] else 0, 1)])
        while queue:
            current_sg, mono_cnt, curr_size = queue.popleft()
            if current_sg in processed: continue
            processed.add(current_sg)
            if curr_size == target_size:
                if mono_cnt == size and (not terminal or any(terminal_lookup[n] for n in current_sg)):
                    k_subgraphs.append(graph_to_string_int(graph.subgraph(current_sg)))
                continue
            current_sg_set = set(current_sg)
            candidates = [s for n in current_sg_set for s in successor_dict[n] if s not in current_sg_set]
            for candidate in candidates:
                new_mono = mono_cnt + (1 if is_mono[candidate] else 0)
                if new_mono > size: continue
                queue.append((tuple(sorted(current_sg_set | {candidate})), new_mono, curr_size + 1))
    return dict(Counter(k_subgraphs))


def get_minimal_ksaccharide_ambiguity(
        glycans: str | list,  # Glycan(s) in IUPAC-condensed nomenclature
        size: int = 2,  # Number of monosaccharides per fragment
        motifs: list[str] | None = None  # Pre-computed motifs (for terminal structures); default: the glycans' k-saccharides
) -> dict:  # Dictionary of precise-k-saccharide : ideal wildcarded k-saccharide
    "Maps each k-saccharide to the form that merges every linkage variant of its backbone seen in the input, plus Sia forms where both Neu5Ac and Neu5Gc versions occur"
    glycans = [glycans] if isinstance(glycans, str) else glycans
    if motifs is None:
        ksaccharides = {}
        for g in glycans:
            graph = _glycan_graph(g)
            ksac_dict = count_unique_subgraphs_of_size_k(graph, size = size, terminal = False)
            for ksac_str in ksac_dict:
                ksaccharides[ksac_str] = ksaccharides.get(ksac_str, 0) + ksac_dict[ksac_str]
    else:
        ksaccharides = {m: 1 for m in motifs}
    linkage_pattern = re.compile(r'\(([ab?])([0-9?/]+)-([0-9?/]+)\)')
    backbone_linkages = defaultdict(lambda: defaultdict(lambda: [set(), set(), set()]))
    for ksac in ksaccharides:
        backbone = linkage_pattern.sub('(LINK)', ksac)
        linkages = linkage_pattern.findall(ksac)
        for i, (anomer, start, end) in enumerate(linkages):
            if anomer != '?':
                backbone_linkages[backbone][i][0].add(anomer)
            for s in start.split('/'):
                if s != '?':
                    backbone_linkages[backbone][i][1].add(s)
            for e in end.split('/'):
                if e != '?':
                    backbone_linkages[backbone][i][2].add(e)
    result = {}
    for ksac in ksaccharides:
        backbone = linkage_pattern.sub('(LINK)', ksac)
        linkages = linkage_pattern.findall(ksac)
        reconstructed = backbone
        for i in range(len(linkages)):
            anomers, starts, ends = backbone_linkages[backbone][i]
            anomer = list(anomers)[0] if len(anomers) == 1 else '?'
            starts_sorted = sorted(starts, key = int) if starts else ['?']
            ends_sorted = sorted(ends, key = int) if ends else ['?']
            start = '/'.join(starts_sorted) if len(starts_sorted) > 1 else starts_sorted[0]
            end = '/'.join(ends_sorted) if len(ends_sorted) > 1 else ends_sorted[0]
            reconstructed = reconstructed.replace('(LINK)', f'({anomer}{start}-{end})', 1)
        result[ksac] = reconstructed
    for sia_type, other_sia in [('Neu5Ac', 'Neu5Gc'), ('Neu5Gc', 'Neu5Ac')]:
        for ksac in list(ksaccharides.keys()):
            if sia_type not in ksac or ksac.replace(sia_type, other_sia) not in ksaccharides:
                continue
            sia_key = ksac.replace(sia_type, 'Sia')
            if sia_key not in result:
                result[sia_key] = result.get(ksac, ksac).replace(sia_type, 'Sia')
    return result


@rescue_glycans
def get_k_saccharides(
        glycans: str | list[str] | set[str],  # Glycan(s) in IUPAC-condensed nomenclature
        size: int = 2,  # Number of monosaccharides per fragment
        up_to: bool = False, # Include fragments up to size k (adds monosaccharides)
        just_motifs: bool = False, # Return nested list of motifs instead of count DataFrame
        terminal: bool = False # Only count terminal fragments
) -> pd.DataFrame | list[list[str]]: # DataFrame of k-saccharide counts or list of motifs per glycan
    "Extracts k-saccharide fragments from glycan sequences with options for different fragment sizes and positions"
    if isinstance(glycans, str):
        glycans = [glycans]
    elif not isinstance(glycans, (list, set)):
        raise TypeError("The input has to be a glycan string or a list or set of glycans")
    if any(k in ''.join(glycans) for k in (';', 'β', 'α', 'RES', '=')):
        raise Exception
    if not glycans or (not up_to and max(g.count('(') + 1 for g in glycans) < size):
        return [] if just_motifs else pd.DataFrame()
    ggraphs = [_glycan_graph(g) for g in glycans]
    if up_to:
        from glycowork.motif.tokenization import SIALIC_KEYS, COMPOSITION_RESIDUES
        wga_letter_data = []
        actual_glycans = [g for g in glycans if not is_composition(g)]
        lib = get_lib(actual_glycans)
        add_sia = {'Neu5Ac', 'Neu5Gc'}.issubset(lib)
        monos = [i for i in lib if i not in linkages and not LINKAGE_NODE_PATTERN.match(i)]
        # a class counts what its wildcard matches: its members, those with a D-/L- prefix (D-Rha in dHex), and their furanoses and ketoses (Araf in Pen, Fru in Hex)
        classes = {cls: get_possible_monosaccharides(cls) for cls in ('Hex', 'dHex', 'HexNAc', 'dHexNAc', 'HexA', 'Pen')}
        # A composition's mass class counts as the residue it stands for (COMPOSITION_RESIDUES), unless the dataset's structures carry another member of the class
        residues = {cls: r for cls, r in COMPOSITION_RESIDUES.items() if not any(m in classes[cls] - {cls, r} for m in monos)}
        for g, gg in zip(glycans, ggraphs):
            if is_composition(g):
                comp_dict = canonicalize_composition(g)
                # a sialic acid of known linkage (H5N4E1L1 from a linkage-specific derivatization) also counts as its residue
                for k, v in list(comp_dict.items()):
                    if base := next((b for b, keys in SIALIC_KEYS.items() if k in keys), None):
                        comp_dict[base] = comp_dict.get(base, 0) + v
                # (the class left at 0 keeps its column, which sums its members below)
                for cls, r in residues.items():
                    if comp_dict.get(cls):
                        comp_dict[r], comp_dict[cls] = comp_dict.get(r, 0) + comp_dict[cls], 0
                wga_letter_data.append(comp_dict)
            else:
                # Counted on graph nodes, since a substring search also counts the Fuc in D-Fuc or the Hep in LDManHep
                c = Counter(_sl(gg))
                wga_letter_data.append({i: c[i] for i in monos})
        wga_letter = pd.DataFrame(wga_letter_data)
        # Sia of every glycan, structure or composition alike (before, only structures had it, so compositions' Neu5Ac could exceed Sia)
        if add_sia:
            wga_letter['Sia'] = wga_letter.reindex(columns = ['Neu5Ac', 'Neu5Gc']).fillna(0).sum(axis = 1)
        _class_map = {cls: members - {cls} for cls, members in classes.items()}
        if not add_sia:
            _class_map['Sia'] = Sia - {'Sia'}
        for cls, members in _class_map.items():
            if cls not in wga_letter.columns:
                continue
            member_cols = [m for m in members if m in wga_letter.columns]
            if member_cols:
                wga_letter[cls] = wga_letter[member_cols].fillna(0).sum(axis = 1) + wga_letter[cls].fillna(0)
    counts_dict = {}
    for s in (range(2, size + 1) if up_to else (size,)):
        frags = [count_unique_subgraphs_of_size_k(g, size = s, terminal = terminal) for g in ggraphs]
        vocab = sorted({f for d in frags for f in d})
        vgraphs = {f: _glycan_graph(f) for f in vocab}
        fuzzy = {i for i, f in enumerate(vocab) if build_wildcard_cache(set(_sl(vgraphs[f]))) or _has_o(vgraphs[f])}
        potentials = get_minimal_ksaccharide_ambiguity(glycans, size = s, motifs = vocab)
        mgraphs = {n: _glycan_graph(n) for n in sorted(set(potentials.keys()) | set(potentials.values()))}
        # A fragment can only contain a motif if it has a compatible label, as written or PTM-wildcarded, for each of the motif's labels, which rules out nearly every pair before subgraph isomorphism
        ptm, by_label, occ = {l: l if LINKAGE_LABEL.match(l) else PTM_REGEX.sub('O', l) for h in (*vgraphs.values(), *mgraphs.values()) for l in _sl(h)}, defaultdict(set), defaultdict(list)
        nm = categorical_node_match_wildcard('string_labels', 'unknown', build_wildcard_cache(set(ptm) | set(ptm.values())), 'termini', 'flexible')
        for i, f in enumerate(vocab):
            for l in _sl(vgraphs[f]):
                by_label[l].add(i)
        comp = {l2: set().union(*(ids for l, ids in by_label.items() if nm({'string_labels': l}, {'string_labels': l2}) or
                                  nm({'string_labels': ptm[l]}, {'string_labels': ptm[l2]}))) for l2 in {l for m in mgraphs.values() for l in _sl(m)}}
        for gi, d in enumerate(frags):
            for f, c in d.items():
                occ[f].append((gi, c))
        # Two rootward chains of equal length (every disaccharide, most larger fragments) can only map position by position, so those pairs need no VF2 search
        chain = {f: _is_chain(h) for f, h in (*vgraphs.items(), *mgraphs.items())}
        for n, m in mgraphs.items():
            cand = sorted(set.intersection(*(comp[l] for l in _sl(m))))
            contains = lambda f: all(nm({'string_labels': ptm[a], 'ptm': a} if o and ptm[a] != a else {'string_labels': a}, {'string_labels': ptm[b], 'ptm': b} if o and ptm[b] != b else {'string_labels': b})
                                     for o in [_has_o(vgraphs[f]) or _has_o(m)] for a, b in zip(_sl(vgraphs[f]), _sl(m))) if chain[f] and chain[n] and len(vgraphs[f]) == len(m) else subgraph_isomorphism(vgraphs[f], m)
            hits = [vocab[i] for i in cand if contains(vocab[i])] if build_wildcard_cache(set(_sl(m))) or _has_o(m) else \
                ([n] if n in vgraphs else []) + [vocab[i] for i in cand if i in fuzzy and vocab[i] != n and contains(vocab[i])]
            counts_dict[n] = col = [0] * len(frags)
            for gi, c in (x for f in hits for x in occ[f]):
                col[gi] += c
    df_counts = pd.DataFrame(counts_dict)
    if up_to:
        combined_df = pd.concat([wga_letter, df_counts], axis = 1).fillna(0).astype(int)
        return combined_df.apply(lambda x: list(combined_df.columns[x > 0]), axis = 1).tolist() if just_motifs else combined_df
    return df_counts.apply(lambda x: list(df_counts.columns[x > 0]), axis = 1).tolist() if just_motifs else df_counts.fillna(0).astype(int)


def get_terminal_structures(
        glycan: str | nx.DiGraph, # IUPAC-condensed glycan sequence or NetworkX graph
        size: int = 1 # Number of monosaccharides in terminal fragment (1 or higher)
) -> list[str]: # List of terminal structures with linkages
    "Identifies terminal monosaccharide sequences from non-reducing ends of glycan structure"
    ggraph = _as_graph(glycan)
    labels = dict(zip(ggraph, _sl(ggraph)))
    result = []
    for k in sorted(ggraph.nodes):
        if ggraph.succ[k] or not ggraph.pred[k] or labels[k] in linkages:
            continue
        # Walk rootward through each residue's parent linkage instead of assuming it is the next node index, which breaks across the parts of a glycan with floating substituents
        structure, node, monos = '', k, 0
        while node is not None and monos < size:
            structure += labels[node]
            monos += 1
            up = next(iter(ggraph.pred[node]), None)
            if up is None:
                break
            structure += '(' + labels[up] + ')'
            node = next(iter(ggraph.pred[up]), None)
        if monos == size:
            result.append(structure)
    return result


def create_correlation_network(
        df: pd.DataFrame, # DataFrame with samples as rows, glycans/motifs as columns
        correlation_threshold: float # Minimum correlation for cluster inclusion
) -> list[set[str]]: # List of sets containing correlated glycans/motifs
    "Groups glycans or motifs into clusters based on abundance correlation patterns"
    # Calculate the correlation matrix
    correlation_matrix = df.corr()
    # Create an adjacency matrix based on the correlation threshold
    adjacency_matrix = correlation_matrix > correlation_threshold
    # Create a graph from the adjacency matrix
    graph = nx.from_numpy_array(adjacency_matrix.values)
    # Use the graph to find connected components (clusters of highly correlated glycans)
    clusters = list(nx.connected_components(graph))
    # Convert indices back to original labels
    return [set(df.columns[list(cluster)]) for cluster in clusters]


def group_glycans_core(
        glycans: list[str], # List of IUPAC-condensed O-glycan sequences
        p_values: list[float] # Statistical test p-values for each glycan
) -> tuple[dict[str, list[str]], dict[str, list[float]]]: # (group:glycans dict, group:p-values dict)
    "Groups O-glycans by core structure (core1, core2, other) for statistical analysis"
    temp = dict(zip(glycans, p_values))
    grouped_glycans, grouped_p_values = {}, {}
    for g in glycans:
        if any(subgraph_isomorphism(g, sub_g) for sub_g in ["GlcNAc(b1-6)GalNAc", "GlcNAcOS(b1-6)GalNAc"]):
            group = "core2"
        elif any(subgraph_isomorphism(g, sub_g) for sub_g in ["Gal(b1-3)GalNAc", "GalOS(b1-3)GalNAc"]):
            group = "core1"
        else:
            group = "rest"
        grouped_glycans.setdefault(group, []).append(g)
        grouped_p_values.setdefault(group, []).append(temp[g])
    return grouped_glycans, grouped_p_values


def group_glycans_sia_fuc(
        glycans: list[str], # List of IUPAC-condensed glycan sequences
        p_values: list[float] # Statistical test p-values for each glycan
) -> tuple[dict[str, list[str]], dict[str, list[float]]]: # (group:glycans dict, group:p-values dict)
    "Groups glycans by sialic acid and fucose content for statistical analysis"
    temp = dict(zip(glycans, p_values))
    grouped_glycans, grouped_p_values = {}, {}
    for g in glycans:
        has_sia = any(s in g for s in ("Neu", "Kdn", "Sia"))
        has_fuc = "Fuc" in g
        if has_sia and has_fuc:
            group = "SiaFuc"
        elif has_sia:
            group = "Sia"
        elif has_fuc:
            group = "Fuc"
        else:
            group = "rest"
        grouped_glycans.setdefault(group, []).append(g)
        grouped_p_values.setdefault(group, []).append(temp[g])
    return grouped_glycans, grouped_p_values


def group_glycans_N_glycan_type(
        glycans: list[str], # List of IUPAC-condensed N-glycan sequences
        p_values: list[float] # Statistical test p-values for each glycan
) -> tuple[dict[str, list[str]], dict[str, list[float]]]: # (group:glycans dict, group:p-values dict)
    "Groups N-glycans by type (complex, hybrid, high-mannose, other) for statistical analysis"
    temp = dict(zip(glycans, p_values))
    grouped_glycans, grouped_p_values = {}, {}
    # An antenna is a HexNAc on either core arm, whatever its linkage; complex carries one on both arms, hybrid on only one
    arms = [compile_pattern("HexNAc-Mana3-."), compile_pattern("HexNAc-Mana6-.")]
    for g in glycans:
        antennae = sum(bool(get_match(arm, g, return_matches = False)) for arm in arms)
        if antennae == 2:
            group = "complex"
        elif antennae == 1:
            group = "hybrid"
        elif g.count("Man") > 3:
            group = "high_man"
        else:
            group = "rest"
        grouped_glycans.setdefault(group, []).append(g)
        grouped_p_values.setdefault(group, []).append(temp[g])
    return grouped_glycans, grouped_p_values


class Lectin():
    def __init__(
            self,
            abbr: list[str], # List of lectin abbreviations
            name: list[str], # List of lectin names
            specificity: dict[str, dict[str, list[str]] | None] = {"primary": None, "secondary": None, "negative": None}, # Binding specificity details
            species: str = "", # Source species
            reference: str = "", # Literature reference
            notes: str = "" # Additional information
    ) -> None:
        "Lectin object storing binding specificity and annotation information"
        self.abbr = abbr
        self.name = name
        self.species = species
        self.reference = reference
        self.notes = notes
        self.specificity = specificity

    def get_all_binding_motifs_count(self) -> int: # Total number of binding motifs
        "Counts total number of primary and secondary binding motifs"
        return len(self.specificity["primary"]) + \
            (len(self.specificity["secondary"]) if self.specificity["secondary"] else 0)

    def get_all_binding_motifs(self) -> list[str]: # List of all binding motifs
        "Returns combined list of primary and secondary binding motifs"
        return list(self.specificity["primary"].keys()) + list(self.specificity["secondary"].keys() if self.specificity["secondary"] else [])

    def show_info(self) -> None:
        "Displays formatted lectin information including specificities"
        print(f"Name(s): {'; '.join(self.name)}\n" +
              f"Abbreviation(s): {'; '.join(self.abbr)}\n" +
              f"Species: {self.species}\n" +
              ''.join(f"Specificity ({key}): {'; '.join(value) if value else 'no information'}\n"
                      for key, value in self.specificity.items()) +
              f"Reference: {self.reference}\nnotes: {self.notes}\n")

    def check_binding(
            self,
            glycan: str # IUPAC-condensed glycan sequence
    ) -> int: # Binding level (0:none, 1:primary, 2:secondary)
        "Evaluates glycan binding to lectin based on motif recognition"
        # A negative motif only blocks the site it sits on, so a blocking feature on one antenna must not veto an intact epitope on another
        blocked = {n for motif, termini in (self.specificity.get("negative") or {}).items()
                   for hit in
                   subgraph_isomorphism(glycan, motif, termini_list = termini, count = True, return_matches = _ANY_ORDER)[1]
                   for n in hit}
        for key, level in (("primary", 1), ("secondary", 2)):
            for motif, termini in (self.specificity.get(key) or {}).items():
                hits = subgraph_isomorphism(glycan, motif, termini_list = termini, count = True, return_matches = _ANY_ORDER)[
                    1]
                if any(not blocked.intersection(hit) for hit in hits):
                    return level
        return 0


def load_lectin_lib() -> dict[int, Lectin]: # Dictionary mapping indices to Lectin objects
    "Loads curated lectin library with binding specificity information"
    from glycowork.glycan_data.loader import lectin_specificity
    lectin_lib = {}
    for i, row in enumerate(lectin_specificity.itertuples()):
        specificity_dict = {"primary": row.specificity_primary, "secondary": row.specificity_secondary, "negative": row.specificity_negative}
        lectin_lib[i] = Lectin(abbr = row.abbreviation.split(","), name = row.name.split(","), specificity = specificity_dict,
                               species = row.species, reference = row.reference, notes = row.notes)
    return lectin_lib


def create_lectin_and_motif_mappings(
        lectin_list: list[str], # List of lectin names/abbreviations
        lectin_lib: dict[int, Lectin] # Library of Lectin objects
) -> tuple[dict[str, int], dict[str, dict[str, int]]]: # (lectin:index dict, motif:{lectin:weight} dict)
    "Creates mappings between lectins and their recognized motifs with binding strength weights"
    useable_lectin_mapping = {}
    motif_mapping = {}
    lib_lectin_lookup = {i: set(abbr.lower() for abbr in lib_lectin.abbr) for i, lib_lectin in lectin_lib.items()}
    # Match user's lectin list (of abbreviations) to the library lectins.
    for lectin in lectin_list:
        lectin_low = lectin.split("_")[0].lower()
        for i, abbr_set in lib_lectin_lookup.items():
            if lectin_low in abbr_set:
                useable_lectin_mapping[lectin] = i
                # When an input lectin is matched to a library lectin, assign weight class 0 and 1 to its primary and secondary motif
                for motif in lectin_lib[i].specificity["primary"]:
                    if motif not in motif_mapping:
                        motif_mapping[motif] = {lectin: 0}
                    else:
                        motif_mapping[motif][lectin] = 0
                if lectin_lib[i].specificity["secondary"] is not None:
                    for motif in lectin_lib[i].specificity["secondary"]:
                        if motif not in motif_mapping:
                            motif_mapping[motif] = {lectin: 1}
                        else:
                            motif_mapping[motif][lectin] = 1
                break
        if lectin not in useable_lectin_mapping:
            print(f'Lectin "{lectin}" is not found in our annotated lectin library and is excluded from analysis.')
    # Now add lectins of weight class 2 and 3
    for motif, mapping in motif_mapping.items():
        for lectin, i in useable_lectin_mapping.items():
            if lectin not in mapping:
                binder = lectin_lib[i].check_binding(motif)
                if binder:
                    motif_mapping[motif][lectin] = 2 if binder == 1 else 3
        # sort lectins by weight class
        motif_mapping[motif] = dict(sorted(mapping.items(), key = lambda x: x[1]))
    return useable_lectin_mapping, motif_mapping


def lectin_motif_scoring(
        useable_lectin_mapping: dict[str, int], # Lectin to index mapping
        motif_mapping: dict[str, dict[str, int]], # Motif to {lectin:weight} mapping
        lectin_score_dict: dict[str, float], # Lectin effect sizes
        lectin_lib: dict[int, Lectin], # Library of Lectin objects
        idf: dict[str, float], # Lectin variance across groups
        class_weight_dict: dict[int, float] = {0: 1, 1: 0.5, 2: 0.5, 3: 0.25}, # Weights for binding classes
        specificity_weight_dict: dict[str, float] = {"<3": 1, "3-4": 0.75, ">4": 0.5}, # Weights for binding specificity
        duplicate_lectin_penalty_factor: float = 0.8 # Penalty for redundant lectins
) -> pd.DataFrame: # DataFrame with scored motifs and supporting evidence, the weights of their lectins (without idf) in attrs
    "Calculates weighted motif scores from lectin binding data incorporating specificity and redundancy factors"
    output, weights = [], {}
    _vc = Counter(useable_lectin_mapping.values())
    useable_lectin_count = {k: _vc[v] for k, v in useable_lectin_mapping.items()}
    for motif, lectins in motif_mapping.items():
        score, weights[motif] = 0, {}
        for lectin, weight_class in lectins.items():
            same_lectin_count = useable_lectin_count[lectin]
            specificity_count = lectin_lib[useable_lectin_mapping[lectin]].get_all_binding_motifs_count()
            tf = 1/specificity_count
            weights[motif][lectin] = class_weight_dict[weight_class] * tf * (duplicate_lectin_penalty_factor ** same_lectin_count if same_lectin_count > 1 else 1)
            score += lectin_score_dict[lectin] * weights[motif][lectin] * idf[lectin]
        output.append({"motif": motif, "lectin(s)": ", ".join(lectins),
                       "change": "down" if score < 0 else "up", "score": round(abs(score), ndigits = 2)})
    df_out = pd.DataFrame(output)
    df_out.attrs['weights'] = weights
    return df_out


def get_glycan_similarity(
        glycan1: str | nx.DiGraph, # IUPAC-condensed glycan sequence or NetworkX graph
        glycan2: str | nx.DiGraph, # IUPAC-condensed glycan sequence or NetworkX graph
        motifs: pd.DataFrame | None = None, # Motif dataframe (name + sequence); defaults to motif_list
        feature_set: str | list[str] = ['known', 'exhaustive', 'terminal'] # Feature types to analyze: known, graph, exhaustive, terminal(1-3), custom, chemical, size_branch
) -> float: # Cosine similarity between glycan1 and glycan2
    "Calculates cosine similarity between two glycans based on their motif count fingerprints"
    from scipy.spatial.distance import cosine
    fp = annotate_dataset([graph_to_string(glycan1), graph_to_string(glycan2)], motifs = motifs,
                          feature_set = feature_set)
    return 1 - cosine(fp.iloc[0].values, fp.iloc[1].values)


_WILDCARDS = ('Hex', 'HexNAc', 'dHex', 'Sia', 'HexA', 'HexN', 'Pen', 'dHexNAc')


@lru_cache(maxsize = 1)
def _class_of() -> dict:  # residue -> the class it generalizes to
    "The class a residue generalizes to, e.g. Gal to Hex: the first class that holds it, as get_possible_monosaccharides spells its members"
    out = {}
    for cls in _WILDCARDS:
        for m in get_possible_monosaccharides(cls):
            out.setdefault(m, cls)
    return out


def _render(pattern: tuple  # (residues, anchored at a non-reducing end, anchored at the reducing end), each residue (label, linkage or None, branches)
            ) -> str:  # Glyco-regular expression
    "Write a pattern of the motif search as the glyco-regular expression it is"
    parts = []
    for res, link, branches in pattern[0]:
        parts += [f"([{'!' if neg else ''}{b}{f'({l})' if l else ''}])" for neg, b, l in branches]
        parts.append(f"{res}{f'({link})' if link else ''}")
    return ('^' if pattern[1] else '') + '-'.join(parts) + ('$' if pattern[2] else '')


class _SearchSpace:
    "The glycans of a motif search: their graphs, which residues they hold, and the parent-child pairs the search grows patterns from"

    def __init__(self, glycans):
        self.graphs = [_as_graph(g) for g in glycans]
        self.holds, self.index, self.pairs, self.kids = defaultdict(lambda: np.zeros(len(glycans), bool)), {}, Counter(), defaultdict(Counter)
        for i, h in enumerate(self.graphs):
            _, up, _, labels, _, _, _ = _residues(h)
            for l, _ in labels:
                self.holds[l][i] = True
            for k, u in enumerate(up):
                if u >= 0:
                    self.pairs[(labels[k][0], labels[k][1], labels[u][0])] += 1
                    self.kids[labels[u][0]][(labels[k][0], labels[k][1])] += 1

    def matches(self, regex, candidates):  # which of the candidate glycans a glyco-regex matches
        out, compiled = np.zeros(len(self.graphs), bool), compile_pattern(regex)
        for i in np.flatnonzero(candidates):
            out[i] = bool(get_match(compiled, self.graphs[i], return_matches = False))
        return out

    def hits(self, pattern):  # which glycans the pattern matches: only those that hold each of its residues, as the matcher itself reads wildcards and PTMs of unknown position, are searched
        candidates = np.ones(len(self.graphs), bool)
        for residue in {r for r, _, _ in pattern[0]} | {b[1] for _, _, brs in pattern[0] for b in brs if not b[0]}:
            if residue not in self.index:
                step = compile_component(compile_pattern(residue)[0])['steps'][0]
                held = [h for l, h in self.holds.items() if _stands_for(step, l, None)]
                self.index[residue] = np.logical_or.reduce(held) if held else np.zeros(len(self.graphs), bool)
            candidates &= self.index[residue]
        return self.matches(_render(pattern), candidates)


def _grow(pattern: tuple,  # Pattern to vary
          data: _SearchSpace,  # Glycans of the search
          pairs: list,  # The dataset's most common (residue, linkage, parent residue) triples
          branches: int = 6  # How many of a residue's observed children to try as a branch
          ) -> list[tuple]:  # Patterns one step away
    "One step of the motif search: extend the chain at either end, generalize a residue to its class, drop a linkage, demand or forbid a branch, or anchor the pattern"
    nodes, start, end = pattern
    classes, out = _class_of(), []
    if not end:  # the chain grows toward the reducing end, which fixes the linkage its last residue sits on
        last = nodes[-1]
        out += [(nodes[:-1] + ((last[0], l, last[2]), (parent, None, ())), start, end) for c, l, parent in pairs
                if c == last[0] and last[1] in (None, l)]
    if not start and not nodes[0][2]:
        out += [(((c, l, ()),) + nodes, start, end) for c, l, parent in pairs if parent == nodes[0][0]]
    for i, (res, link, brs) in enumerate(nodes):
        if (c := classes.get(res)) and res != c:
            out.append((nodes[:i] + ((c, link, brs),) + nodes[i + 1:], start, end))
        if link:
            out.append((nodes[:i] + ((res, None, brs),) + nodes[i + 1:], start, end))
        # the first residue's only child would be the chain itself, so branches hang off the residues behind it
        if i and len(brs) < 2:
            for (c, l), _ in data.kids.get(res, Counter()).most_common(branches):
                if not any(b[1] == c and b[2] == l for b in brs) and (nodes[i - 1][0], nodes[i - 1][1]) != (c, l):
                    out += [(nodes[:i] + ((res, link, brs + ((neg, c, l),)),) + nodes[i + 1:], start, end) for neg in (True, False)]
    if not start and not nodes[0][2]:
        out.append((nodes, True, end))
    if not end:
        out.append((nodes, start, True))
    return out


def _learn_motifs(glycans: list[str],  # Glycans in IUPAC-condensed nomenclature
                  values: np.ndarray,  # One number per glycan: binding, an effect size, a fold change
                  top: int = 5,  # At most how many determinants to return: a pattern that shares most of its glycans with one already returned is that determinant written more or less fully, not another one
                  beam: int = 12,  # Patterns carried from one round of the search to the next
                  rounds: int = 4,  # How often each pattern is grown
                  penalty: float = 0.01,  # Score a pattern loses per residue, branch, and anchor, which keeps it from fitting noise
                  min_frac: float = 0.02  # Fraction of the glycans a pattern has to match to be scored, at least five of them
                  ) -> tuple[list[str], np.ndarray]:  # The patterns as glyco-regexes, best first, and the rows of the glycans they were not searched on
    "Search glyco-regular expression space for the patterns whose presence tracks the values, one per determinant: half the glycans are searched, the other half decides which patterns hold up, each having to track what the ones before it leave unexplained, and is what a caller may then test them on"
    rows = defaultdict(list)  # a glycan measured in several rows is one observation, and all its rows go to the same half
    for i, (g, v) in enumerate(zip(glycans, values)):
        if np.isfinite(v) and not is_composition(g):
            rows[g].append(i)
    glycans, y = list(rows), np.array([np.mean([values[i] for i in idx]) for idx in rows.values()])
    n = len(glycans)
    if n < 40:
        raise ValueError(f"Learning motifs needs at least 40 glycans with a value, to search half of them and hold the other half back, got {n}.")
    order = np.random.default_rng(0).permutation(n)
    search, rest = np.sort(order[:n // 2]), np.sort(order[n // 2:])
    held, y_held = [glycans[i] for i in rest], y[rest]
    glycans, y, n = [glycans[i] for i in search], y[search], len(search)
    data = _SearchSpace(glycans)
    order = np.random.default_rng(0).permutation(n)
    half_a, half_b = np.sort(order[::2]), np.sort(order[1::2])

    def standardized(idx):  # the values of one half, centered and scaled there, and zero everywhere else
        out = np.zeros(n)
        out[idx] = (y[idx] - y[idx].mean()) / (y[idx].std() or 1)
        return out

    y_a, y_b = standardized(half_a), standardized(half_b)
    floor = max(2, int(min_frac * len(half_a)))  # two of each class is the least a correlation can be read from, which only binds on a small dataset
    support = max(5, int(min_frac * n))  # a pattern that holds for a handful of glycans is noise, however well it correlates on them
    common = [k for k, _ in data.pairs.most_common(40)]
    seeds = [(((c, l, ()), (parent, None, ())), False, False) for c, l, parent in common[:30]]
    # the single residues, commonest first, since a set of them would seed the search in an order that depends on PYTHONHASHSEED
    singles = Counter()
    for (child, _, parent), k in data.pairs.items():
        singles[child] += k
        singles[parent] += k
    seeds += [(((r, None, ()),), False, False) for r, _ in singles.most_common()]
    seen = {}

    def correlation(hit, values, idx):  # point-biserial correlation of a pattern's presence with the values of one half
        k, m = int(hit[idx].sum()), len(idx)
        if k < floor or k > m - floor:
            return 0.0
        return float(values[idx][hit[idx]].sum() / m / np.sqrt((k / m) * (1 - k / m)))

    def score(pattern):  # a pattern's score: how well it holds on both halves of the glycans, minus what its specificity costs
        key = _render(pattern)
        if key not in seen:
            hit = data.hits(pattern)
            r_a, r_b = correlation(hit, y_a, half_a), correlation(hit, y_b, half_b)
            stable = min(abs(r_a), abs(r_b)) if r_a * r_b > 0 and hit.sum() >= support else 0.0
            size = len(pattern[0]) + sum(len(b) for _, _, b in pattern[0]) + pattern[1] + pattern[2]
            seen[key] = (stable - penalty * size, hit)
        return seen[key][0]

    best = sorted(((score(p), p) for p in seeds), key = lambda x: -x[0])[:beam]
    everything = list(best)
    for _ in range(rounds):
        grown = [(score(q), q) for _, p in best for q in _grow(p, data, common)]
        everything += grown
        best, taken = [], set()
        for s, p in sorted(grown + best, key = lambda x: -x[0]):
            if (key := seen[_render(p)][1].tobytes()) not in taken:
                taken.add(key)
                best.append((s, p))
            if len(best) >= beam:
                break
    out, taken, candidates = [], [], []
    for s, p in sorted(everything, key = lambda x: -x[0]):
        hit = seen[_render(p)][1]
        # a pattern that picks out all but a handful of the same glycans as a better one is the same hypothesis, however differently it is written
        if any(int((hit ^ other).sum()) < floor for other in taken):
            continue
        taken.append(hit)
        candidates.append(('r' + _render(p), correlation(hit, y_a, half_a) + correlation(hit, y_b, half_b)))
        if len(candidates) >= 4 * top:
            break
    # a pattern earns its place only by still tracking, on the glycans it was not searched on, what the patterns already taken leave unexplained: a determinant written more or less fully is one determinant
    space = _SearchSpace(held)
    z = (y_held - y_held.mean()) / (y_held.std() or 1)
    bar, chosen = 3 / np.sqrt(len(held)), np.ones((len(held), 1))
    for name, trained in candidates:
        hit = space.matches(name[1:], np.ones(len(held), bool)).astype(float)
        if not 1 < hit.sum() < len(held) - 1:
            continue
        # a pattern sharing most of its glycans with one already taken is that determinant written more or less fully, not a second one
        if any(np.dot(hit, c) > 0.5 * min(hit.sum(), c.sum()) for c in chosen.T[1:]):
            continue
        # what the pattern and the values still share once every pattern already taken is regressed out of both
        x, rest_z = [v - chosen @ np.linalg.lstsq(chosen, v, rcond = None)[0] for v in (hit, z)]
        if x.std() < 1e-9 or rest_z.std() < 1e-9:
            continue
        r = float(np.dot(x, rest_z) / (np.linalg.norm(x) * np.linalg.norm(rest_z)))
        if abs(r) > bar and r * trained > 0:
            out.append(name)
            chosen = np.column_stack([chosen, hit])
        if len(out) >= top:
            break
    return out, np.array(sorted(i for g in held for i in rows[g]))
