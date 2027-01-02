from __future__ import annotations
import re
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain
from glycowork.glycan_data.loader import lib, pd, nx, resolve_motif_name
from glycowork.motif.processing import canonicalize_iupac, get_possible_linkages, get_possible_monosaccharides
from glycowork.motif.graph import graph_to_string, categorical_node_match_wildcard, build_wildcard_cache, LINKAGE_LABEL, PTM_REGEX, GlycanGraph, _glycan_graph, _as_graph, _slim, _is_graph

TO_ASCII = str.maketrans({'α': 'a', 'β': 'b', '–': '-', '−': '-', '→': '-'})
BARE_LINKAGE = re.compile(r'(?<!\()([ab?][12]-(?:\d+(?:/\d+)*|\?))(?=[-A-Z.()\[\]|^$%{*+]|$)')  # Galb1-4GlcNAc; with a lowercase letter behind it, the digit starts a name (Gala1-6dTal)
RESIDUE = re.compile(r'(?:(?<=[DL])-|-(?=ol\b|onic|aric|ulos|uronic|Anhydro)|(?<=Anhydro)-|[^-()\[\]{}|^$%!*+<>])+')  # the dashes inside a residue name (Glc-ol, 3,6-Anhydro-Gal, D-Fuc) are no linkages
LINKAGE = re.compile(r'\(([ab?]?)([\d?]+)-([\d?/]+)\)')
SHORTHAND = re.compile(r'(.+?)([ab?])(\d+(?:/\d+)*|\?)')  # \d+, as the glycolyl O11 of Neu5Gc takes Fuc(a1-11)
GROUP_SHORTHAND = re.compile(r'([ab](?=[\d?])|\?(?=\d))(\d+(?:/\d+)*|\?)')
KETOSE = re.compile(r'Neu|Kd|Ko|Sia|Leg|Pse|Aci|Dha|Fus|Sug|Fru|Sor|Tag|Psi|Xul|Sed|ulos')  # residues linked from C2
QUANTIFIER = re.compile(r'(?:\{(\d*)(,?)(\d*)\}|([*+?]))(\??)')
LOOKAROUND = re.compile(r'\((\?<?[=!])')


@dataclass(frozen = True, eq = False, slots = True)
class _Step:
    "One step of a glyco-regular expression: a residue (names) or a group of alternative sequences of steps (alts), which either continues the chain, hangs off the residue that comes next (branch), or must not hang there (absent)"
    names: tuple = ()  # (residue, linkage or None) pairs, one of which the residue has to be, or none of which if negated
    negated: bool = False
    bans: bool = False  # written with a leading !, which keeps the residue out of the glycan, where [^...] instead takes a residue that is none of the names
    alts: tuple = ()
    low: int = 1
    high: int | None = 1
    lazy: bool = False
    kind: str = 'chain'
    before: tuple = ()  # conditions on its first residue: '^', '%', or (lookaround, sequence)
    after: tuple = ()  # conditions on its last residue: '$', '%', or (lookaround, sequence)


def _fail(s, i, why):
    s, rest = (x.replace('Monosaccharide', '.') for x in (s, s[i:]))
    raise ValueError(f"{why} at {repr(rest) if rest else 'the end'} in glyco-regular expression '{s}'")


def _known(name):  # whether a glycan could spell a residue like this
    options = get_possible_monosaccharides(name)
    return name in lib or (all(o in lib for o in options) if '/' in name else any(o in lib for o in options))


def _linked(name, anomer, position):  # the (residue, linkage) pairs of a shorthand such as Gala3, which leaves out the anomeric carbon
    return tuple((name, f'{anomer}{c}-{position}') for c in ('12' if name == 'Monosaccharide' else '2' if KETOSE.search(name) else '1'))


def _parse(s: str, # Glyco-regular expression, as normalized by preprocess_pattern
           i: int = 0 # Where to start
           ) -> tuple[tuple[_Step, ...], list[list], int]: # (steps, [start, end, 'residue'/'group'/'iupac'] of how each is written, end of the sequence)
    "Reads a sequence of steps, up to the end of the expression or of the group it is in"
    steps, spans, before, after, begin, behind = [], [], (), (), None, False
    while i < len(s) and s[i] not in '|])':
        if s[i] == '-':
            i, behind = i + 1, False
            continue
        begin = i if begin is None else begin
        # An anchor or lookaround right behind a step belongs to that step, else to the next one
        look = LOOKAROUND.match(s, i)
        if look or s[i] in '^$%':
            if look:
                seq, _, i = _parse(s, i = look.end())
                if not seq or s[i:i + 1] != ')':
                    _fail(s, look.start(), "Empty or unclosed lookahead/lookbehind")
                cond, onward = (look[1], seq), behind or (look[1] in ('?=', '?!') and s[look.end()] == '-')
                first, last = (cond,) * (not onward), (cond,) * onward
            else:
                first, last = (s[i],) * (s[i] != '$'), (s[i],) * (s[i] != '^')
            i += 1
            if behind:
                steps[-1] = replace(steps[-1], before = steps[-1].before + first, after = steps[-1].after + last)
                spans[-1][1], begin = i, None
            else:
                before, after = before + first, after + last
            continue
        start, form = i, 'group' if s[i] in '([' else 'residue'
        if form == 'residue':
            negated = s[i] == '!'
            if not (hit := RESIDUE.match(s, i + negated)) or hit[0][0] == '?':
                _fail(s, i, "Nothing to repeat" if s[i] in '*+?' else "Expected a residue")
            name, i = hit[0], hit.end()
            bare = name.removesuffix('?')  # a final ? can be the unknown position of a linkage (Gala?) or a quantifier (Gal?, Gala3?)
            reads = [(short, len(name) - len(text)) for text in (name, bare) if (short := SHORTHAND.fullmatch(text))]
            if link := LINKAGE.match(s, i):
                names, i = ((name, f"{link[1]}{'2' if link[2] == '1' and re.match('Neu|Kdn|Sia', name) else link[2]}-{link[3]}"),), link.end()
            elif read := next((x for x in reads if _known(x[0][1])), None if _known(bare) else next(iter(reads), None)):
                names, i = _linked(*read[0].groups()), i - read[1]
            else:
                names, i = ((bare, None),), i - len(name) + len(bare)
            step = _Step(names = names, negated = negated, bans = negated)
        else:
            branch, negated, alts = s[i] == '(', s.startswith('[^', i), []
            i += negated
            while not alts or s[i:i + 1] == '|':
                seq, _, i = _parse(s, i = i + 1)
                alts.append(seq or _fail(s, start, "Empty group"))
            if s[i:i + 1] != (')' if branch else ']'):
                _fail(s, start, "Unbalanced brackets")
            i, step = i + 1, _Step(alts = tuple(alts), kind = 'branch' if branch else 'chain')
            if not branch and all(len(a) == 1 and a[0].names and not (a[0].negated and len(alts) + negated > 1) and not a[0].before + a[0].after for a in alts):
                step = _Step(names = tuple(chain.from_iterable(a[0].names for a in alts)), negated = negated or alts[0][0].negated, bans = alts[0][0].bans)
            elif negated:
                _fail(s, start, "[^...] excludes single residues, use a lookaround such as (?<!Neu5Ac-Gal-) for longer ones,")
            if not branch and (link := GROUP_SHORTHAND.match(s, i)):  # [Gal|Man]b4 links every alternative
                i, link = link.end(), link.groups()
                if step.negated:
                    step = replace(step, before = (('?=', (_Step(names = _linked('Monosaccharide', *link)),)),))
                else:
                    ends = [a[-1] if a[-1].names else _fail(s, start, "A linkage needs a group that ends in a residue") for a in step.alts or ((step,),)]
                    ends = [replace(e, names = tuple(chain.from_iterable(((n, l),) if l else _linked(n, *link) for n, l in e.names))) for e in ends]
                    step = replace(step, alts = tuple(a[:-1] + (e,) for a, e in zip(step.alts, ends))) if step.alts else ends[0]
            elif not branch and s[start - 1:start] != '-' and (s.startswith('[', i) or RESIDUE.match(s, i)) and s[i] != '?' and all(a[-1].names and a[-1].names[0][1] for a in alts):
                step, form = _Step(alts = tuple(alts), kind = 'branch'), 'iupac'  # Gal(b1-4)[Fuc(a1-3)]GlcNAc
        if count := QUANTIFIER.match(s, i):
            low, high = {'*': (0, None), '+': (1, None), '?': (0, 1)}.get(count[4]) or (int(count[1] or 0), int(count[3]) if count[3] else None if count[2] else int(count[1] or 0))
            if not (count[1] or count[3] or count[4]) or (high is not None and low > high):
                _fail(s, i, "Not a valid occurrence range")
            i, form = count.end(), 'group'
            if step.kind == 'branch' or (low, high) != (1, 1):
                step = replace(step if step.kind == 'branch' else _Step(alts = ((step,),)), low = low, high = high, lazy = bool(count[5]))
        elif s.startswith('{', i):
            _fail(s, i, "Not a valid occurrence range")
        if step.kind == 'branch' and len(step.alts) == len(step.alts[0]) == 1 and (ban := step.alts[0][0]).bans:  # ([!Fuca3]) bans the branch, as a leading !Fuca3- does, while ([^Fuca3]) demands a branch that is not it
            step = _Step(alts = ((replace(ban, negated = False),),), kind = 'absent')
        steps.append(replace(step, before = before + step.before, after = after + step.after))
        spans.append([begin, i, form])
        before, after, begin, behind = (), (), None, True
    if before or after:
        _fail(s, i, "Expected a residue for the anchor or lookaround")
    if len(steps) > 1 and spans[0][2] == 'residue' and steps[0].negated:  # as in a motif, !Neu5Ac-Gal is a Gal without Neu5Ac
        steps[1] = replace(steps[1], before = steps[0].before + steps[1].before)
        steps[0] = _Step(alts = ((_Step(names = steps[0].names),),), kind = 'absent')
    return tuple(steps), spans, i


def _glycoletters(steps):  # every (residue, linkage or None) pair of an expression
    for step in steps:
        yield from step.names
        for seq in chain(step.alts, (c[1] for c in step.before + step.after if isinstance(c, tuple))):
            yield from _glycoletters(seq)


def _named_motif(hit):  # <LewisX> as a group, with the positions its motif_list entry asks for
    motif, spec = resolve_motif_name(hit[1]) or _fail(hit.string, hit.start(), "No motif of this name")
    marks = iter(spec)
    return f"[{motif[1:]}]" if motif.startswith('r') else '[' + re.sub(
        r'([^()\[\]]+)(\([^()]*\))?', lambda m: m[0] + {'terminal': '^' if m[2] else '$', 'internal': '%'}.get(next(marks, ''), ''), motif) + ']'


@lru_cache(maxsize = 4096)
def _chunks(pattern):  # the chunks of an expression and what to warn about
    s = re.sub(r'<(\w[^<>]*)>', _named_motif, re.sub(r'\s', '', pattern.translate(TO_ASCII)).removeprefix('r'))
    s = BARE_LINKAGE.sub(r'(\1)', s).replace('.', 'Monosaccharide')
    steps, spans, end = _parse(s)
    if end < len(s):
        _fail(s, end, "Alternatives without brackets, as in [Hex|HexNAc]," if s[end] == '|' else "Unbalanced brackets")
    # Residues in a row form one chunk, every group its own, written so that each chunk means the same on its own
    chunks, run = [], None
    for k, (step, (start, stop, form)) in enumerate(zip(steps, spans)):
        text = s[start:stop]
        if form == 'residue' and run is not None:
            chunks[-1] = s[run:stop]
            continue
        run = start if form == 'residue' else None
        if form == 'iupac':
            text = f'({text})'
        elif run is not None and step.negated and k:
            text, run = f'[{text}]', None
        elif run is not None and step.kind == 'absent' and spans[1][2] != 'residue':
            text, run = f"([{text}{'' if step.alts[0][0].names[0][1] else '??'}])", None
        chunks.append(text)
    pairs = set(_glycoletters(steps))
    unknown = sorted({n for n, _ in pairs if not _known(n)} | {l for _, l in pairs if l and l not in lib and not get_possible_linkages(l)})
    if not unknown:
        return tuple(chunks), None
    from difflib import get_close_matches
    names = {n.lower(): n for n in lib}
    hints = {t: close[0] for t in unknown if (close := [f'<{t}>'] if resolve_motif_name(t) else [names[n] for n in get_close_matches(t.lower(), names, n = 1, cutoff = 0.75)])}
    return tuple(chunks), (f"{unknown} in glyco-regular expression '{pattern}' are not known glycoletters; such a chunk can only match a glycan that spells them the same way"
                           + ''.join(f". Did you mean {h} instead of {t}?" for t, h in hints.items()))


def preprocess_pattern(pattern: str # Glyco-regular expression like "Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc"
                       ) -> list[str]: # List of pattern chunks
    "Transform glyco-regular expression into chunks, rejecting malformed ones"
    chunks, unknown = _chunks(pattern)
    if unknown:
        warnings.warn(unknown)
    return list(chunks)


def _motifs(seq):  # IUPAC-condensed forms of what every match of a sequence holds; none if that is not one connected piece
    forms, linked = [''], lambda m: m if m.endswith(')') else f'{m}(?1-?)'
    for step in seq:
        inner = [_motifs(a) for a in step.alts]
        if step.names:
            parts = [f"{'!' * step.negated}{n}{f'({l})' if l else ''}" for n, l in step.names]
        elif step.kind != 'chain' and not step.low:
            continue
        elif not all(inner) or (step.kind == 'chain' and not step.low == step.high == 1):
            return []
        else:
            parts = [m if step.kind == 'chain' else f"[{'!' * (step.kind == 'absent')}{linked(m)}]" for m in chain.from_iterable(inner)]
        forms = [f + m if f.endswith(']') else linked(f) + m if f else m.strip('[]') if step.kind != 'chain' else m for f in forms for m in parts]
    return forms if seq[-1].kind == 'chain' else []


def compile_component(pattern_component: str # Chunk of glyco-regular expression
                      ) -> dict: # Motifs that a match of the chunk holds one of (none if they cannot be written as motifs), occurrence bounds (max None: any number), whether it is a branch or asserts absence, and the steps the matcher runs
    "Compile a pattern chunk"
    steps = _parse(pattern_component)[0]
    group = steps[0] if len(steps) == 1 and steps[0].alts else _Step(alts = (steps,))
    motifs = [_motifs(a) for a in group.alts] if steps else []
    return {'motifs': list(chain.from_iterable(motifs)) if all(motifs) else [], 'min': group.low, 'max': group.high, 'absent': group.kind == 'absent',
            'branch': group.kind != 'chain', 'steps': steps}


@lru_cache(maxsize = 4096)
def _compiled(chunks):  # the components of a pre-compiled pattern, which are only read
    return tuple(map(compile_component, chunks))


@lru_cache(maxsize = 200_000)
def _stands_for(step, label, link):  # whether a residue with this label and linkage is one of a step's names, labels being compared as subgraph_isomorphism compares them
    def fits(want, seen):
        if want == seen:
            return True
        data = [{'string_labels': PTM_REGEX.sub('O', l), 'ptm': l} if 'O' in want + seen and not LINKAGE_LABEL.match(l) and PTM_REGEX.search(l) else {'string_labels': l} for l in (seen, want)]
        return categorical_node_match_wildcard('string_labels', 'unknown', build_wildcard_cache({d['string_labels'] for d in data}), 'termini', 'flexible')(*data)
    return any(fits(n, label) and (l is None or (link is not None and fits(l, link))) for n, l in step.names)


def _residues(ggraph):  # the residues of a glycan graph from the lowest node up: nodes, index of the parent residue (-1 for none), linkage nodes, labels, {(label, linkage): bitmask of residues}, and bitmasks of the non-reducing ends and the reducing end
    if ggraph.hits is None:
        order, label, pred, bond = sorted(ggraph.nodes), {n: d.get('string_labels', '') for n, d in ggraph.nodes.items()}, ggraph.pred, {}
        for n in reversed(order):  # residues and linkages alternate from the root, which is a linkage in a motif that ends in a dangling one
            bond[n] = not bond[pred[n][0]] if pred[n] else bool(LINKAGE_LABEL.match(label[n]))
        nodes = [n for n in order if not bond[n]]
        index, up, labels, where, inner = {n: i for i, n in enumerate(nodes)}, [], [], {}, 0
        for i, n in enumerate(nodes):
            link = pred[n][0] if pred[n] else None
            up.append(index[pred[link][0]] if link is not None and pred[link] else -1)
            labels.append((label[n], None if link is None else label[link]))
            where[labels[-1]] = where.get(labels[-1], 0) | 1 << i
            inner |= 1 << up[-1] if up[-1] >= 0 else 0
        root = 0  # floating parts are numbered above the main one, so its reducing end is what the lowest residue leads to
        while up and up[root] >= 0:
            root = up[root]
        ggraph.hits = nodes, up, [pred[n][0] if pred[n] else None for n in nodes], labels, where, (1 << len(nodes)) - 1 & ~inner, 1 << root
    return ggraph.hits


def _bits(mask):  # the set bits of a bitmask, lowest first
    while mask:
        yield (mask & -mask).bit_length() - 1
        mask &= mask - 1


def trace_matches(components: list[dict], # Compiled pattern chunks
                  ggraph: GlycanGraph | nx.DiGraph # Glycan graph
                  ) -> list[list[int]]: # Node lists of complete matches, ordered by their lowest node
    "Find the largest match of a pattern from each residue, leaving out matches inside other ones"
    nodes, up, bonds, _, where, ends, root = _residues(_slim(ggraph))
    steps, everything, memo, spots = tuple(chain.from_iterable(c['steps'] for c in components)), (1 << len(nodes)) - 1, {}, {}
    if len(steps) == 1 and steps[0].kind == 'branch':
        steps = (replace(steps[0], kind = 'chain'),)

    # Sets of residues are bitmasks; walk, repeat, and hanging are memoized, so nested quantifiers cannot blow up
    def named(step):  # residues that a step's names stand for
        if step not in memo:
            hits = 0
            for (label, link), at in where.items():
                if _stands_for(step, label, link):
                    hits |= at
            memo[step] = everything & ~hits if step.negated else hits
        return memo[step]

    def possible(seq):  # whether the glycan has every residue a sequence cannot do without
        for s in seq:
            if not named(s) if s.names else s.low and s.kind != 'absent' and not any(map(possible, s.alts)):
                return False
        return True

    def allowed(conds, last):  # residues fulfilling the conditions on a step's first or last residue
        if (key := (conds, last)) not in memo:
            out = everything
            for c in conds:
                if isinstance(c, tuple):
                    look, seq = c
                    hits = hanging((seq,)) if '<' in look else [i for i in range(len(up)) if walk(seq, 0, up[i], 1 << i)] if last else [i for i in range(len(up)) if walk(seq, 0, i, 0)]
                    mask = sum(1 << i for i in hits)
                    out &= ~mask if '!' in look else mask
                else:
                    out &= ends if c == '^' else root if c == '$' else ~root if last else ~ends
            memo[key] = out
        return memo[key]

    def sits(step):  # residues a residue step can match
        if step not in spots:
            out = named(step)
            out &= allowed(step.before, False) if step.before and out else out
            spots[step] = out & allowed(step.after, True) if step.after and out else out
        return spots[step]

    def starts(seq):  # residues a sequence can start on; one that starts with branches starts on the residue they hang off
        if (key := (seq, 'starts')) not in memo:
            out = 0
            for step in seq:
                if step.names:
                    out |= sits(step)
                    break
                elif step.kind == 'chain':
                    for a in step.alts:
                        out |= starts(a)
                    if step.low:
                        break
            else:
                out = everything
            memo[key] = out
        return memo[key]

    def distinct(ways):  # of the ways that begin on the same residue and leave off at the same point only the first can ever count, which keeps their number small
        if len(ways) < 2:
            return ways
        out = {}
        for way in ways:
            out.setdefault((way[0] & -way[0], *way[1:]), way)
        return list(out.values())

    def hanging(alts):  # {residue: (first residue, topmost residues, all residues) of what matches one of the sequences and hangs off it}, largest first
        if alts not in memo:
            memo[alts] = out = {}
            for seq in alts:
                for i in _bits(starts(seq)):
                    for mask, at, used in walk(seq, 0, i, 0):
                        if mask and at >= 0:
                            out.setdefault(at, []).append((i, used, mask))
            for found in out.values():
                found.sort(key = lambda h: (-h[2].bit_count(), h[0]))
        return memo[alts]

    def repeat(step, n, at, used):  # walk through what is left of a group after n rounds
        if (key := (step, n, at, used)) not in memo:
            done = [(0, at, used)] if n >= step.low and (not n or not step.after or used & allowed(step.after, True)) else []
            more = []
            if at >= 0 and (step.high is None or n < step.high) and (n or not step.before or allowed(step.before, False) >> at & 1):
                rounds = [r for seq in step.alts if starts(seq) >> at & 1 for r in walk(seq, 0, at, used) if r[0]]
                n = n + 1 if step.high is not None or n < max(step.low, 1) else n
                more = [(mask | rest, end, left) for mask, top, hung in sorted(rounds, key = lambda r: -r[0].bit_count()) for rest, end, left in repeat(step, n, top, hung)]
            memo[key] = distinct(done + more if step.lazy else more + done)
        return memo[key]

    def walk(seq, k, at, used):  # ways to match a sequence from its step k and residue at on, whose children in used are taken: (residues, next residue, its taken children), preferred ones first
        run = 0
        while k < len(seq) and seq[k].names:
            if at < 0 or not sits(seq[k]) >> at & 1:
                return []
            run |= 1 << at
            k, at, used = k + 1, up[at], 1 << at
        if k == len(seq):
            return [(run, at, used)]
        if (key := (seq, k, at, used)) not in memo:
            step = seq[k]
            if step.kind == 'chain':
                ways = repeat(step, 0, at, used)
            else:
                pool = [h for h in hanging(step.alts).get(at, ()) if not h[1] & used and allowed(step.before, False) >> h[0] & 1 and h[1] & allowed(step.after, True)]
                if step.kind == 'absent':
                    ways = [] if pool else [(0, at, used)]
                else:
                    picks = [[(0, at, used)]]  # ways to pick 0, 1, 2, ... branches that share no residue
                    while picks[-1] and (step.high is None or len(picks) <= step.high):
                        picks.append(distinct([(mask | residues, at, hung | top) for mask, _, hung in picks[-1] for _, top, residues in pool if not top & hung]))
                    ways = chain.from_iterable(picks[step.low:] if step.lazy else reversed(picks[step.low:]))
            memo[key] = distinct([(mask | rest, end, left) for mask, top, hung in ways for rest, end, left in walk(seq, k + 1, top, hung)])
        return [(run | mask, end, left) for mask, end, left in memo[key]] if run else memo[key]

    best = {}
    for i in _bits(starts(steps)) if steps and possible(steps) else ():
        first = {}
        for mask, at, used in walk(steps, 0, i, 0):
            mask |= 1 << at if used & (used - 1) else 0  # branches at the end of an expression come with the residue they hang off
            first.setdefault(mask & -mask, mask)
        for low, mask in first.items():
            if low and mask.bit_count() > best.get(low, 0).bit_count():
                best[low] = mask
    return [sorted(chain((nodes[i] for i in _bits(m)), (bonds[i] for i in _bits(m) if up[i] >= 0 and m >> up[i] & 1))) for _, m in sorted(best.items()) if not any(m & o == m != o for o in best.values())]


def format_retrieved_matches(lists: list[list[int]], # List of traces
                             ggraph: GlycanGraph | nx.DiGraph # Glycan graph
                             ) -> list[str]: # Matching glycan strings
    "Convert traces into glycan strings"
    out, ggraph = [], _slim(ggraph)
    for t in lists:
        # an unbranched match is written straight from its nodes, which run from its first to its last residue
        straight = all(a in ggraph.succ[b] for a, b in zip(t, t[1:]))
        out.append(''.join(f"({d['string_labels']})" if k % 2 else d['string_labels'] for k, d in enumerate(ggraph.nodes[n] for n in t)) if straight else graph_to_string(ggraph.subgraph(set(t))))
    return [s for s, _ in sorted(zip(out, lists), key = lambda x: (-len(x[0]), x[1][0]))]


def compile_pattern(pattern: str # Glyco-regular expression, e.g., "Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc"
                    ) -> list[str]: # Pre-compiled pattern chunks
    "Pre-compile glyco-regular expression for faster processing"
    return preprocess_pattern(pattern)


def get_match(pattern: str | list[str], # Expression or pre-compiled pattern; e.g., "Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc"
              glycan: str | GlycanGraph | nx.DiGraph, # Glycan string or graph
              return_matches: bool | str = True # Whether to return matches vs boolean; 'nodes' returns each match as the list of its nodes in the glycan graph
              ) -> bool | list[str] | list[list[int]]: # Match results
    "Find matches for glyco-regular expression in glycan"
    if isinstance(glycan, str):
        if any(k in glycan for k in (';', '-D-', 'RES', '=', 'α', 'β')) or (
                '(' not in glycan and re.search(r'[ab?][12]-', glycan)):
            glycan = canonicalize_iupac(glycan)
        ggraph = _glycan_graph(glycan)
    elif _is_graph(glycan):
        ggraph = _slim(glycan)
    else:
        raise ValueError(
            f"get_match expects one glycan as a string or graph, got {type(glycan).__name__}; for several glycans at once use get_match_batch.")
    traces = trace_matches(_compiled(tuple(preprocess_pattern(pattern) if isinstance(pattern, str) else pattern)), ggraph)
    return traces if return_matches == 'nodes' else format_retrieved_matches(traces, ggraph) if return_matches else bool(traces)


def explain_match(pattern: str, # Glyco-regular expression, e.g., "Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc"
                  glycan: str | GlycanGraph | nx.DiGraph | None = None # Glycan string or graph; without one, only the expression is explained
                  ) -> pd.DataFrame: # One row per pattern chunk, with what it compiled to, how often it occurs, and how many matches the expression has up to and including it
    "Show what each chunk of a glyco-regular expression means and where it does or does not occur in a glycan"
    ggraph, rows, components = None if glycan is None else _as_graph(glycan), [], []
    for chunk in preprocess_pattern(pattern):
        components.append(c := compile_component(chunk))
        conds = list(chain.from_iterable(s.before + s.after for s in c['steps']))
        rows.append({'chunk': chunk, 'matches': ' | '.join(c['motifs']), 'occurrences': f"{c['min']}-{c['max']}" if c['max'] is not None else f"{c['min']}+",
                     'branch': c['branch'], 'position': ','.join(name for mark, name in (('$', 'end'), ('%', 'internal'), ('^', 'start')) if mark in conds),
                     'lookaround': ' '.join(f"{k[0]}:{','.join(_motifs(k[1]))}" for k in conds if isinstance(k, tuple))})
        if ggraph is not None:
            rows[-1] |= {'hits_in_glycan': 'asserts absence' if c['absent'] else len(trace_matches([c], ggraph)), 'matches_so_far': len(trace_matches(components, ggraph))}
    return pd.DataFrame(rows)


def get_match_batch(pattern: str | list[str], # Expression or pre-compiled pattern; e.g., "Hex-HexNAc-([Hex|Fuc]){1,2}-HexNAc"
                    glycan_list: str | GlycanGraph | nx.DiGraph | list[str | GlycanGraph | nx.DiGraph], # Glycan(s) as strings or graphs
                    return_matches: bool | str = True # Whether to return matches vs boolean; 'nodes' returns each match as the list of its nodes in the glycan graph
                    ) -> list[bool] | list[list[str]] | list[list[list[int]]]: # Match results for each glycan
    "Find glyco-regular expression matches in list of glycans"
    pattern = compile_pattern(pattern) if isinstance(pattern, str) else pattern
    glycan_list = [glycan_list] if isinstance(glycan_list, str) or _is_graph(glycan_list) else glycan_list
    out = []
    for g in glycan_list:
        try:
            out.append(get_match(pattern, g, return_matches = return_matches))
        except Exception as e:
            raise ValueError(f"get_match failed on glycan '{g}': {e}") from e
    return out


def motif_to_regex(motif: str # Glycan in IUPAC-condensed
                   ) -> str: # Regular expression
    "Convert glycan motif to regular expression pattern"
    motif = canonicalize_iupac(motif) if '!' not in motif else motif
    _, up, _, labels, _, _, root = _residues(_glycan_graph(motif))
    depth = {}
    for i in range(len(up)):
        depth[i] = 1 + max((depth[c] for c in range(i) if up[c] == i), default = 0)

    def write(i):  # the longest path to residue i as the main chain, everything else that hangs off it as branch groups
        kids = [c for c in range(i) if up[c] == i]
        main = max(kids, key = lambda c: (depth[c], -c), default = None)
        label, link = labels[i]
        short = re.fullmatch(r'([ab])[12]-(\d+(?:/\d+)*|\?)', link or '')
        return ('' if main is None else write(main)) + ''.join(f"([{write(c).strip('-')}]){{1}}-" for c in kids if c != main) + (
            label if link is None else f'{label}{short[1]}{short[2]}-' if short and _linked(label, *short.groups()) == ((label, link),) else f'{label}({link})')

    pattern, control = write(root.bit_length() - 1).strip('-'), motif
    if '!' in motif:  # the motif itself violates its own absence constraints, so validate on the positive skeleton
        ggraph = _glycan_graph(motif)
        negated = {n for n, d in ggraph.nodes.items() if d['string_labels'].startswith('!')}
        negated |= {ggraph.pred[n][0] for n in negated if ggraph.pred[n]}
        control = graph_to_string(ggraph.subgraph(set(ggraph) - negated))
    if not get_match(pattern, control, return_matches = False):
        raise ValueError(
            f"Could not build a working glyco-regular expression for motif '{motif}' (generated pattern: '{pattern}').")
    return pattern
