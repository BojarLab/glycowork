#!/usr/bin/env python
"""Regenerate glycowork/motif/glytoucan_ids.json.xz, the GlyTouCan IDs that df_glycan does not carry.

Every value is either a sequence or another GlyTouCan ID whose sequence the key takes (a df_glycan ID, or an
ID in this file that holds a sequence). Sources are GlyCosmos' bulk downloads (CC BY 4.0), the full GlyTouCan
WURCS list and the archived-to-replacement ID table:

    python bin/build_glytoucan_ids.py
    python bin/build_glytoucan_ids.py glycosmos_glycans_list.csv glycosmos_glycans_archive_mapping.csv

Each WURCS goes through canonicalize_iupac and is then sensibly specified, i.e., only uncertainty that biology
leaves no room for is filled in, so that a GlyTouCan entry with, say, '?' in the chitobiose core resolves to the
glycan we would write instead of being carried as is or not supported at all:
* N-glycan core (GlcNAc root, or its alditol or aglycone form, with GlcNAc-Man on it): GlcNAc(b1-4)GlcNAc and
  Man(b1-4); the Man arms a1-3 and a1-6 when they are identical, else both a1-3/6 (one known position fixes the
  other); a GlcNAc on the core Man is the bisecting b1-4, a Xyl b1-2; a lone GlcNAc on an arm Man without Man
  children is b1-2 (MGAT1/MGAT2, which MGAT4/5 need first); a Fuc on the root a1-3/6; Man on Man is alpha
  anywhere in the glycan; floating Man/GlcNAc parts are alpha/beta.
* Everywhere else, an unknown anomer is filled when df_glycan glycans show one anomer in >= 99% of >= 30
  occurrences of (donor, carbon, position, acceptor), else (donor, carbon, acceptor), else the donor alone; the
  most specific context with enough occurrences decides, so an ambiguous context is never overruled by a coarser
  one. A missing position is filled the same way from (donor, anomer, acceptor). Generic residues (Hex, HexNAc,
  ...) are never filled.
The result is then matched to df_glycan (both canonicalized): the df_glycan glycan it equals, else the only
df_glycan glycan that refines it (compare_glycans(..., subsumes = True)), else the result itself. A match with an
ID becomes an alias to that ID; IDs sharing one new sequence alias the one whose own structure is that sequence
(else the first ID). An ID that df_glycan puts on several glycans (a glycan and its alditol, or wildcard copies)
gets the one of its own glycans that equals or alone refines its record, else the record's match. Compositions,
repeating units, and cyclic or bridged structures are left out. Nothing of the previous file is kept: the
hand-curated aliases of the former backup_gids.json pointed 8,374 of 19,626 checkable IDs at vaguer or different
glycans (Oct 2026), and the rest are reproduced by these rules.
"""
import re
import sys
import json
import lzma
import warnings
from pathlib import Path
from itertools import islice
from collections import Counter, defaultdict
from multiprocessing import Pool
import networkx as nx
import pandas as pd

LINK = re.compile(r'^([ab?])([\d?])-([\d?/]+)$')
GID = re.compile(r'G\d{5}[A-Z]{2}')
GENERIC = {'Hex', 'HexNAc', 'HexN', 'HexA', 'dHex', '6dHex', 'Pen', 'Sia', 'Hep', 'Monosaccharide'}
OUT = Path(__file__).resolve().parents[1] / 'glycowork' / 'motif' / 'glytoucan_ids.json.xz'


def decide(counts, n = 30, frac = 0.99):
    "(the dominant value if it reaches frac, else None; whether there were n occurrences to decide on)"
    total = sum(counts.values()) if counts else 0
    if total < n:
        return None, False
    value, hits = counts.most_common(1)[0]
    return (value if hits / total >= frac else None), True


def set_link(lab, node, anomer, pos):
    "Sets a linkage label where it does not contradict what is already stated"
    a, c, p = LINK.match(lab[node]).groups()
    if a in ('?', anomer) and (p == '?' or pos in p.split('/') or set(pos.split('/')) >= set(p.split('/'))):
        lab[node] = f'{anomer}{c}-{pos}' if p == '?' or '/' in p else f'{anomer}{c}-{p}'


def resolve(wurcs):
    "WURCS to (canonical, sensibly specified, best df_glycan match) or (None, None, None)"
    warnings.filterwarnings('ignore')
    from glycowork.motif.processing import canonicalize_iupac
    from glycowork.motif.graph import glycan_to_nxGraph, graph_to_string, compare_glycans
    from glycowork.motif.tokenization import glycan_to_composition
    try:
        canon = canonicalize_iupac(wurcs)
        if canon.startswith('{') and '(' not in canon[canon.rindex('}') + 1:]:  # floating parts on a bare residue are a composition (also WURCS without any linkage, which GlyCosmos leaves unclassified), and compare_glycans would place every part
            return None, None, None
        g = glycan_to_nxGraph(canon)
        lab = dict(g.nodes(data = 'string_labels'))
        links = [n for n in g if LINK.match(lab[n] or '')]
        kids = lambda m: [(L, next(iter(g.successors(L)))) for L in g.successors(m) if L in links and g.out_degree(L)]
        root = max(n for n in g if g.in_degree(n) == 0 and n not in links)
        done = set()
        core = [(L1, L2, c2) for L1, c1 in kids(root) if lab[c1] == 'GlcNAc' for L2, c2 in kids(c1) if lab[c2] == 'Man']
        if re.fullmatch(r'GlcNAc(?:-ol|1[A-Z][A-Za-z]*)?', lab[root]) and len(core) == 1:
            L1, L2, cman = core[0]
            set_link(lab, L1, 'b', '4')
            set_link(lab, L2, 'b', '4')
            done |= {L1, L2}
            mans = [(L, c) for L, c in kids(cman) if lab[c] == 'Man']
            ps = [LINK.match(lab[L]).group(3) for L, _ in mans]
            if len(mans) == 2 and all(p in ('?', '3', '6', '3/6') for p in ps):
                fixed = [p for p in ps if p in ('3', '6')]
                if len(fixed) == 1:
                    ps = [p if p in ('3', '6') else '63'[fixed[0] == '6'] for p in ps]
                elif not fixed:
                    arms = [graph_to_string(g.subgraph(nx.descendants(g, c) | {c})) for _, c in mans]
                    ps = ['3', '6'] if arms[0] == arms[1] else ['3/6', '3/6']
                for (L, _), p in zip(mans, ps):
                    set_link(lab, L, 'a', p)
                    done.add(L)
            elif len(mans) == 1 and ps[0] in ('?', '3', '6', '3/6'):
                set_link(lab, mans[0][0], 'a', '3/6' if ps[0] == '?' else ps[0])
                done.add(mans[0][0])
            for L, c in kids(cman):
                if lab[c] in ('GlcNAc', 'Xyl') and (mans or lab[c] == 'Xyl'):
                    set_link(lab, L, 'b', '4' if lab[c] == 'GlcNAc' else '2')
                    done.add(L)
            for _, arm in mans:  # a lone GlcNAc on a trimmed arm is the MGAT1/MGAT2 product, which MGAT4/5 need first: b1-2 (95.9% of 7,383 such df_glycan arms, the rest mostly MS assignments)
                gn = [L for L, c in kids(arm) if lab[c] == 'GlcNAc']
                if len(gn) == 1 and not any(lab[c] == 'Man' for _, c in kids(arm)):
                    set_link(lab, gn[0], 'b', '2')
                    done.add(gn[0])
            for m in nx.descendants(g, cman):
                for L, c in (kids(m) if lab[m] == 'Man' else []):
                    if lab[c] == 'Man' and L not in done and lab[L][0] == '?':
                        lab[L] = 'a' + lab[L][1:]
            for L in links:
                dn = list(g.successors(L))
                if not g.in_degree(L) and len(dn) == 1 and lab[dn[0]] in ('Man', 'GlcNAc') and lab[L][0] == '?':
                    lab[L] = ('a' if lab[dn[0]] == 'Man' else 'b') + lab[L][1:]
            for L, c in kids(root):
                if lab[c] == 'Fuc':
                    set_link(lab, L, 'a', '3/6')
                    done.add(L)
        for L in links:
            dn, ac = list(g.successors(L)), list(g.predecessors(L))
            if L in done or '?' not in lab[L] or len(dn) != 1 or lab[dn[0]] in GENERIC:
                continue
            d, a = lab[dn[0]], (lab[ac[0]] if ac else None)
            x, c, p = LINK.match(lab[L]).groups()
            if x == '?':
                for key in ([(d, c, p, a)] if p.isdigit() and a else []) + ([(d, c, a)] if a else []) + [(d,)]:
                    value, enough = decide(ANOMERS.get(key))
                    if enough:
                        x = value or '?'
                        break
            if p == '?' and x != '?' and a:
                p = decide(POSITIONS.get((d, x + c, a)))[0] or '?'
            lab[L] = f'{x}{c}-{p}'
        nx.set_node_attributes(g, lab, 'string_labels')
        sens = canonicalize_iupac(graph_to_string(g))
        g = glycan_to_nxGraph(sens)
        valid = canonicalize_iupac(sens) == sens and '|' not in sens and all(
            l and l != '?' and (not LINK.match(l) or g.out_degree(n)) for n, l in g.nodes(data = 'string_labels'))
        if not valid:
            return None, None, None
        try:  # a failed comparison loses the match, not the record
            comp = glycan_to_composition(sens)
            cands = BUCKETS.get((frozenset(comp.items()), sens.endswith('-ol')), ()) if comp else ()
            hits = [g for g in cands if g == sens] or list(islice((g for g in cands if compare_glycans(sens, g, subsumes = True)), 2))  # a second match already leaves the record as it is
        except Exception:
            hits = []
        return canon, sens, hits[0] if len(hits) == 1 else sens
    except Exception:  # unparseable, repeating, cyclic or otherwise inexpressible structures
        return None, None, None


def init(anomers, positions, buckets):
    "Hands the df_glycan linkage statistics and canonical glycans (by composition and alditol) to a worker"
    global ANOMERS, POSITIONS, BUCKETS
    ANOMERS, POSITIONS, BUCKETS = anomers, positions, buckets


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    from glycowork.glycan_data.loader import df_glycan
    from glycowork.motif.graph import glycan_to_nxGraph, compare_glycans
    from glycowork.motif.processing import canonicalize_iupac
    from glycowork.motif.tokenization import glycan_to_composition
    anomers, positions = defaultdict(Counter), defaultdict(Counter)
    for glycan in df_glycan.glycan.unique():
        try:
            g = glycan_to_nxGraph(glycan)
        except Exception:
            continue
        lab = dict(g.nodes(data = 'string_labels'))
        for n, l in lab.items():
            m = LINK.match(l or '')
            dn, ac = list(g.successors(n)), list(g.predecessors(n))
            if not m or len(dn) != 1 or len(ac) != 1 or m.group(1) == '?':
                continue
            (x, c, p), d, a = m.groups(), lab[dn[0]], lab[ac[0]]
            for key in [(d, c, p, a), (d, c, a), (d,)]:
                anomers[key][x] += 1
            if p.isdigit():
                positions[(d, x + c, a)][p] += 1
    src = sys.argv[1:] or ['https://download.glycosmos.org/glycosmos_glycans_list.csv', 'https://download.glycosmos.org/glycosmos_glycans_archive_mapping.csv']
    gtc = pd.read_csv(src[0], usecols = ['Accession Number', 'WURCS', 'Subsumption'], keep_default_na = False)
    gtc = gtc[~gtc.Subsumption.isin(['Monosaccharide composition with linkage', 'Base composition with linkage'])]
    by_id, buckets = defaultdict(set), defaultdict(set)
    for glycan, gid in zip(df_glycan.glycan, df_glycan.glytoucan_id):
        try:
            canon = canonicalize_iupac(glycan)
            comp = glycan_to_composition(canon)
        except Exception:
            continue
        if isinstance(gid, str):
            by_id[gid].add(canon)
        if comp:
            buckets[(frozenset(comp.items()), canon.endswith('-ol'))].add(canon)
    with Pool(4, initializer = init, initargs = (anomers, positions, {k: sorted(v) for k, v in buckets.items()}), maxtasksperchild = 10) as pool:  # glycowork's caches grow ~35 MB per 1,000 records in a worker, so each is replaced after 10 chunks (5,000 records); one worker per core exhausted 31.5 GB
        res = pool.map(resolve, gtc.WURCS.tolist(), chunksize = 500)
    df_ids = set(df_glycan.glytoucan_id.dropna())
    canon_to_id = defaultdict(set)
    for gid, cs in by_id.items():
        if len(cs) == 1:  # an ID that df_glycan puts on several glycans gets its own entry below and is never an alias target
            canon_to_id[next(iter(cs))].add(gid)
    records = [(gid, c, s, b) for gid, (c, s, b) in zip(gtc['Accession Number'], res) if s]
    todo = [t for t in records if t[0] not in df_ids]
    rep = {}
    for gid, c, s, b in sorted(todo, key = lambda t: (t[1] != t[3], t[2] != t[3], t[0])):  # an ID whose own structure is the sequence holds it
        rep.setdefault(b, gid)
    out = {gid: min(canon_to_id[b]) if b in canon_to_id else (b if rep[b] == gid else rep[b]) for gid, _, _, b in todo}
    for gid, _, s, b in records:
        if len(by_id.get(gid, ())) > 1:  # its own glycan that equals or alone refines the record, else the record's best match
            own = sorted(by_id[gid])
            hits = [g for g in own if g == s] or [g for g in own if compare_glycans(s, g, subsumes = True)]
            out[gid] = hits[0] if len(hits) == 1 else b
    for old, new in pd.read_csv(src[1], keep_default_na = False).values:
        new = new.rsplit('/', 1)[-1]
        if old not in df_ids and old not in out and (new in df_ids or new in out):
            out[old] = new if new in df_ids or not GID.fullmatch(out[new]) else out[new]
    with lzma.open(OUT, 'wt', preset = 9 | lzma.PRESET_EXTREME, encoding = 'utf-8') as f:  # the settings of bin/audit_df_glycan.py, which rewrites this file too
        f.write(json.dumps(dict(sorted(out.items())), separators = (',', ':')))
    print(f'{len(out)} IDs: {sum(not GID.fullmatch(v) for v in out.values())} sequences, {sum(v in df_ids for v in out.values())} aliases into df_glycan')
