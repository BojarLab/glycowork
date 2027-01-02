from __future__ import annotations
import inspect
import sys
import json
import lzma
import re
import warnings
from random import choice
from functools import wraps, lru_cache, cmp_to_key
from collections import defaultdict, Counter
from pathlib import Path
from types import SimpleNamespace, MappingProxyType
from itertools import combinations, permutations
from typing import Callable, Generator
from glycowork.glycan_data import loader
from glycowork.glycan_data.loader import (unwrap, multireplace, find_nth, lib, HexOS, HexNAcOS,
                                          linkages, Hex, HexNAc, dHex, Sia, HexA, Pen, pd, np)

_parent = Path(__file__).parent
with open(_parent / "common_names.json", encoding = 'utf-8') as f:  # holds non-ASCII keys ('gd1α'), which Windows' default cp1252 decodes into mojibake
    GLYCAN_MAPPINGS = {re.sub(r'[-_]', '', k): v for k, v in json.load(
        f).items()}  # keyed separator-free, so 'LNFP-VI', 'LNFP VI' and 'lnfp_vi' all hit one entry
with open(_parent / "wurcs_tokens.json", encoding = 'utf-8') as f:
    monosaccharide_mapping = json.load(f)
with open(_parent / "glyconnect_to_glytoucan.json", encoding = 'utf-8') as f:
    GLYCONNECT_TO_GLYTOUCAN = json.load(f)

# for canonicalize_iupac
replace_dic = {'αα': 'a', 'alpha': 'a', 'beta': 'b', 'Nac': 'NAc', 'nac': 'NAc', 'AC': 'Ac', 'Nc': 'NAc', 'Nue': 'Neu', 'NeuAc': 'Neu5Ac', 'NeuNAc': 'Neu5Ac', 'NeuGc': 'Neu5Gc', 'b)': ')', 'a)': ')', '-man': '-Man',
               'α': 'a', 'ββ': 'b', 'β': 'b', 'N(Gc)': 'NGc', 'GL': 'Gl', 'GaN': 'GalN', '(9Ac)': '9Ac', '5,9Ac2': '5Ac9Ac', '4,5Ac2': '4Ac5Ac', '4,5Ac': '4Ac5Ac', 'Talp': 'Tal', 'manp': 'man', 'Ribp': 'Rib',
               'KDN': 'Kdn', 'OSO3': 'S', '-O-Su-': 'S', '-O-Sulfo': 'S', '-sulfo': 'S', '-Sulfo': 'S', '-O-SO3': 'S', '-O-phospho': 'P', '-phospho': 'P', '-O-Su)': 'S)', '-H2PO3': 'P', '(S)': 'S', 'SO3-': 'S', 'SO3(-)': 'S', 'SO3': 'S', 'So3': 'S', 'SO4': 'S', '-O-sulfo': 'S', 'H2PO3': 'P', 'PO3': 'P', '(P)': 'P', 'PO4': 'P', 'L-6dGal': 'Fuc', 'L-6dGalHep': 'L-6dGalHep', 'Hepp': 'Hep', 'Arap': 'Ara', 'Lyxp': 'Lyx',
               '–': '-', ' ': '', 'ß': 'b', '.': '', '→': '-', '->': '-', '*': '', 'Ga(': 'Gal(', 'aa': 'a', 'bb': 'b', 'PCho': 'PCho', 'Pc': 'PCho', 'PC': 'PCho', 'Rhap': 'Rha', 'Quip': 'Qui', 'Sorp': 'Sor', 'Tagp': 'Tag',
               'Glcp': 'Glc', 'Galp': 'Gal', 'Manp': 'Man', 'Fucp': 'Fuc', 'Neup': 'Neu', 'a?': 'a1', 'Kdop': 'Kdo', 'Abep': 'Abe', 'Kdnp': 'Kdn', 'KDNp': 'Kdn', 'GlN': 'GlcN', 'Altp': 'Alt', 'Allp': 'All',
               '5Ac4Ac': '4Ac5Ac', '(-)': '(?1-?)', '(?-?)': '(?1-?)', '?-?)': '1-?)', '5ac': '5Ac', '-_': '-?', 'Idop': 'Ido', 'Xylp': 'Xyl', 'Gulp': 'Gul', '-Cer': '1Cer', 'bCer': '1Cer', 'βCer': '1Cer', "'Cer": 'Cer', '↔': '-', '(z': '(?', '-z)': '-?)', '-glcp': '-Glc',
               'lXGc?': 'Gc', 'lXGc': 'Gc', 'lXAc?': 'Ac', 'lXAc': 'Ac', 'CER': 'Cer', 'anh': '-Anhydro-', 'euac': 'eu5Ac', '⍺': 'a', 'Xlu': 'Xul'}  # Xlu was glycowork's name for xylulose up to 1.12
CANONICALIZE = re.compile('|'.join(map(re.escape, sorted(replace_dic.keys(), key = len, reverse = True))))
_POST_PROCESS = {'u5Ac(b1': 'u5Ac(b2', 'u5Gc(b1': 'u5Gc(b2', 'Fuc(?': 'Fuc(a',
                 'GalS': 'GalOS', 'GlcS': 'GlcOS', 'GlcNAcS': 'GlcNAcOS', 'GalNAcS': 'GalNAcOS', 'SGal': 'GalOS', 'Kdn(?': 'Kdn(a', '5Ac(a2-?': '5Ac(a2-3/6', '5Gc(a2-?': '5Gc(a2-3/6',
                 'Kdn(a1': 'Kdn(a2', 'Kdn(b1': 'Kdn(b2', '(x': '(?', 'manHep': 'ManHep', 'amino': 'N'}
_MOD_NAMES = 'OPPEtN|OPEtN|PPEtN|PEtN|OPCho|PCho|NAc|NGc|NAm|NFo|NMe|NS|OAc|OMe|OS|OPOMe|OPMe|OPP|OP|PMe|PP|CMe|Lac|Pyr|SH|Ac|Gc|Me|Et|Fo|A|N|S|P'
_MOD_UNIT = re.compile(rf'\d+(?:EtN|GroA(?![a-z])|GroN|NLac|{_MOD_NAMES}|[A-Z][a-z]*)|{_MOD_NAMES}|[A-Z]')  # a numbered ethanolamine (Gal6EtN), glyceric acid (Rha2GroA), serinol amide (GalA6GroN), or N-lactoyl (QuiNAc4NLac) is one unit, not 6Et, 2Gro, 6Gro, or 4N plus an amine, an acid, or a lactyl
CSDB_COMMENT = re.compile(r'\s*//.*$')
CSDB_SUBSTITUENT = re.compile(r'\bSubst\b', flags = re.IGNORECASE)
COMMON_ENANTIOMER = {"L-Fuc": "Fuc", "D-Gal": "Gal", "D-Man": "Man", "D-Glc": "Glc", "L-Alt": "Alt", "L-All": "All", "L-Ara": "Ara", "D-Gul": "Gul", "D-Lyx": "Lyx",
                     "D-Oli": "Oli", "D-Qui": "Qui", "L-Rha": "Rha", "D-Psi": "Psi", "L-Ido": "Ido", "D-Fru": "Fru", "D-Rib": "Rib", "L-Sor": "Sor", "D-Tag": "Tag", "D-Tal": "Tal", "D-6dTal": "6dTal",
                     "D-Xyl": "Xyl", "D-Mur": "Mur", "D-Neu": "Neu", "D-Kdn": "Kdn", "D-Kdo": "Kdo", "D-Abe": "Abe", "L-Aci": "Aci", "D-Aco": "Aco", "L-Api": "Api",
                     "L-Asc": "Asc", "D-Bac": "Bac", "L-Col": "Col", "D-Dha": "Dha", "D-Dig": "Dig", "L-Fus": "Fus", "D-Ko": "Ko", "D-Leg": "Leg", "D-Par": "Par",
                     "L-Pau": "Pau", "D-Per": "Per", "L-Pse": "Pse", "D-Sed": "Sed", "D-Tyv": "Tyv", "D-Vio": "Vio", "L-Yer": "Yer"}  # every trivial name of up to three letters that smiles.ENANTIOMER configures, since glycan_to_iupac_extended states D/L for all of them
# Named monosaccharides (Man9GlcNAc2, Glc3Man9GlcNAc2, GlcA, Xyl, ...) count as their base residue, like in glycan_to_composition
_CODE_TO_NAME = {m: base for base, pool in (('Hex', Hex), ('HexNAc', HexNAc), ('dHex', dHex), ('dHexNAc', loader.dHexNAc), ('HexA', HexA), ('HexN', loader.HexN), ('Pen', Pen)) for m in sorted(pool)} | {
                 'H': 'Hex', 'N': 'HexNAc', 'F': 'dHex', 'A': 'Neu5Ac', 'G': 'Neu5Gc', 'NeuGc': 'Neu5Gc', 'Gc': 'Neu5Gc', 'HexAc': 'HexNAc', 'deHex': 'dHex',
                 'Neu5Ac': 'Neu5Ac', 'NeuAc': 'Neu5Ac', 'NeuNAc': 'Neu5Ac', 'HexNac': 'HexNAc', 'HexNc': 'HexNAc', 'hex': 'Hex', 'KDN': 'Kdn', 'OAc': 'Ac',
                 'Su': 'S', 's': 'S', 'Sul': 'S', 'Sulfo': 'Sulf', 'Sulph': 'Sulf', 'Sulfate': 'Sulf', 'Sulphate': 'Sulf', 'p': 'P', 'Phospho': 'P', 'Phos': 'P', 'Phosphate': 'P',
                 'Pent': 'Pen', 'Deoxyhexose': 'dHex',
                 'X': 'Pen', 'HN': 'HexN', 'UA': 'HexA', 'Acetyl': 'Ac', 'NeuAz': 'Neu5Az', 'NeuNAz': 'Neu5Az', 'NeuGly': 'Neu5Gly'} | {
                 # Linkage-specific sialic acid derivatives of LaCyTools, MassyTools, GlycoGenius, and GlyCombo name the linkage: an ethyl or methyl ester or a dimethylamide is
                 # a2-6, a lactone or (lactone-derived) amide a2-3 (or a2-8/9), as written in the field's E and L codes and as glycowork's composition keys keep them
                 code: sia for sia, codes in (('Neu5Ac_a2-6', ('E', 'M', 'eNeuAc', 'dNeuAc')), ('Neu5Ac_a2-3', ('L', 'Am', 'lNeuAc', 'amNeuAc')), ('Neu5Gc_a2-6', ('Ge', 'EG', 'eNeuGc', 'dNeuGc')),
                                              ('Neu5Gc_a2-3', ('Gl', 'AmG', 'lNeuGc', 'amNeuGc')), ('Kdn_a2-6', ('KdnE',)), ('Kdn_a2-3', ('KdnL',))) for code in codes}
_SULFATE_CODES = frozenset({'Su', 's', 'Sul'})
_COMP_TABLE_FORM = re.compile(r'(?:\s*(?:Neu5[AG]c|NH4|[A-Za-z]+)(?:\[[+-]?[\d.]+\])?\(\d+\))+|(?:\s*\((?:NH4|[A-Za-z]+)\)\d+)+\s*|\{[^{}]*:\s*\d+[^{}]*\}(?:\$\S*)?')  # HexNAc(4)Hex(5) (Byonic), H(5)N(4)A(2)F(1) (pGlyco), NeuAc[+13.0316](2) (GlyHunter), (Hex)5 (HexNAc)2 (GlyCombo; GlycoMod's '+ (Man)3(GlcNAc)2' stays a sequence), {Hex:5; HexNAc:4} (GlycReSoft)
_NAME_TO_CODE = {'Hex': 'H', 'HexNAc': 'N', 'dHex': 'F', 'Neu5Ac': 'A', 'Neu5Ac_a2-6': 'E', 'Neu5Ac_a2-3': 'L', 'Neu5Gc': 'G', 'Neu5Gc_a2-6': 'Ge', 'Neu5Gc_a2-3': 'Gl', 'HexNAz': 'HexNAz', 'HexNGly': 'HexNGly', 'Neu5Az': 'NeuAz', 'Neu5Gly': 'NeuGly',
                 'Kdn_a2-6': 'KdnE', 'Kdn_a2-3': 'KdnL', 'HexA': 'HexA', 'Pen': 'Pen', 'S': 'S', 'P': 'P'}
_COMP_ORDER = {k: i for i, k in enumerate(_NAME_TO_CODE)}
_COMP_ENGINE_NAMES = {'byonic': {'HexNAc': 'HexNAc', 'Hex': 'Hex', 'dHex': 'Fuc', 'Neu5Ac': 'NeuAc', 'Neu5Gc': 'NeuGc', 'Kdn': 'KDN', 'HexA': 'HexA', 'HexN': 'HexN', 'Pen': 'Pent', 'S': 'Sulfo', 'P': 'Phospho'},
                      'glycresoft': {'Pen': 'Pen', 'dHex': 'Fuc', 'Hex': 'Hex', 'HexN': 'HexN', 'HexA': 'HexA', 'HexNAc': 'HexNAc', 'Kdn': 'Kdn', 'Neu5Ac': 'Neu5Ac', 'Neu5Gc': 'Neu5Gc',
                                     'Ac': '@acetyl', 'Me': '@methyl', 'P': '@phosphate', 'S': '@sulfate'}}  # composition names in glycan databases of search engines, in their usual order
_COMP_MASS_SUFFIX = re.compile(r'\s*%.*$')  # "HexNAc(4)Hex(5) % 1702.5814" (MSFragger-Glyco, Byonic) into "HexNAc(4)Hex(5)"
_COMP_ADDUCT = re.compile(r'\s*\[\d*M(?:[+-]\d*[A-Z][A-Za-z\d]*)+\]\d*[+-]*|(?:\s*\+\s*\d*(?:Na|K|Li|NH4|Ammonium|Fe|Ca|Mg|H)\+*(?:\([+-][\d.]+\))?)+$')  # an ion written after the composition, "H5N4F1 [M+Na]+", "H5N4F1+2Na", or StrucGP's "N4H5F1S1+Ammonium(+17)"
_ADDUCTS = frozenset({'Na', 'NH4', 'Ammonium', 'Fe', 'Li', 'Ca', 'Mg'})  # adducts written as residues, "HexNAc(4)Hex(5)Na(1)" (MSFragger-Glyco) or {Hex:5; HexNAc:4; Na:1}; K and H only count as adducts after '+', since single letters are residue codes in shorthand (H is Hex)
_COMP_TOKEN = re.compile(r'(\D+)(\d*)')  # "Hex5HexNAc4Fuc" into (Hex, 5), (HexNAc, 4), (Fuc, '')
_IUPAC_LINKAGE = re.compile(r'\([ab?]?[\d?]+-[\d?/]+\)')  # "(b1-4)", "(a2-3/6)"; no composition format writes one
_CLASS_POOLS = {
    'O': 'GalNAc|GalNAcOS|GalNAc[46]S|Man|Fuc|Gal|GlcNAc|GlcNAcOS|GlcNAc6S',
    'N': 'GlcNAc',
    'free': 'Glc|GlcOS|Glc3S|GlcNAc|GlcNAcOS|Gal|GalOS|Gal3S|Ins',
    'lipid': 'Glc|GlcOS|Glc3S|GlcNAc|GlcNAcOS|Gal|GalOS|Gal3S|Ins'
}
_N_CORE_BRANCHED = re.compile(r'Man\(b1-4\)(?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\])*GlcNAc(?:\(b1-4\)(?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\])*GlcNAc)?$')  # a chitobiose core whose GlcNAc carry branches: Fuc(a1-3/6), Gal(b1-4)Fuc(a1-6), two fucoses, a core fucose on the distal GlcNAc
# the furanoses (Araf), ketoses (Fru, Fruf) and apiose with the formula of a class, which map_to_basic counts to it, so that its wildcard matches them; de_wildcard_glycoletter draws none of them
OTHER_FORMS = {'Hex': {'Glcf', 'Manf', 'Altf', 'Hexf', 'Fru', 'Fruf', 'Psi', 'Psif', 'Sor', 'Sorf', 'Tag', 'Tagf'}, 'dHex': {'Fucf', 'Rhaf', '6dAltf', '6dTalf'},
               'HexNAc': {'GlcfNAc', 'GalfNAc', 'ManfNAc'}, 'dHexNAc': {'FucfNAc'}, 'Pen': {'Araf', 'Xylf', 'Ribf', 'Lyxf', 'Penf', 'Api', 'Apif', 'Xul', 'Xulf'}}
_OTHER_FORM_NAMES = frozenset().union(*OTHER_FORMS.values())
# a class holds its members written with a D-/L- prefix too, as the rarer enantiomer (L-Gal, D-Rha) is of the class
_WILDCARD_MONO = {k: frozenset(m for x in v for m in (x, f'D-{x}', f'L-{x}')) for k, v in {
    'Hex': Hex | OTHER_FORMS['Hex'], 'HexNAc': HexNAc | OTHER_FORMS['HexNAc'], 'HexN': loader.HexN, 'dHex': dHex | OTHER_FORMS['dHex'], 'dHexNAc': loader.dHexNAc | OTHER_FORMS['dHexNAc'], 'Sia': Sia, 'HexA': HexA,
    'Pen': Pen | OTHER_FORMS['Pen'], 'HexOS': HexOS | {f"{x}OS" for x in OTHER_FORMS['Hex']}, 'HexNAcOS': HexNAcOS | {f"{x}OS" for x in OTHER_FORMS['HexNAc']},
    'Monosaccharide': set().union(*[Hex, HexOS, HexNAc, HexNAcOS, dHex, loader.dHexNAc, Sia, HexA, Pen], _OTHER_FORM_NAMES)}.items()}
# a class with a modification or as an alditol (HexOP, HexA2S, Hexf, HexNAc-ol), as map_to_basic writes it, stands for its members modified alike
CLASS_FORM = re.compile(r'(HexNAc|HexN|HexA|Hex|dHexNAc|dHex|Sia|Pen)(.*)')
OXFORD_MANN_ONLY = re.compile(r"\A(?:M|Man)-?\d+\Z", re.IGNORECASE)
OXFORD_HAS_NONZERO_DIGIT = re.compile(r"[1-9]")
OXFORD_FORBIDDEN_IUPAC = re.compile(r"\([a-z]?\d-\d\)")
OXFORD_LONE_RESIDUE = re.compile(r"(?:[DL]-)?(?:(?:Gal|Glc|Man[AN])(?!.*(?:Man|Gal|Glc|M\d)).*|Man(?:(?:O|\dO?)(?:Lac|NAc|NS|Ac|Me|SH|PP|P|S|F|N|Cl|Br|I))+A?N?)")  # GlcN3Lac, GlcNAc6SO3, Man2F6P: one residue with substituents; Oxford starts with Man at most, and with a count after it (Man9GlcNAc2)
OXFORD_FORBIDDEN_LINKAGE = re.compile(r"(?<!G)[ab]\d")  # Ga2 is Oxford's count of alpha-Gal, not a linkage
OXFORD_REQ_TOKEN = re.compile(r"(?:A\d+|G(?:\(\d\))?\d+|Sg?(?:\([368](?:,[368])*\))?\d+|F(?:\(\d\))?|F\d+|Bi?|M\d+|H\d+|N\d+|E\d+|L\d+|Lac(?:DiNAc)?\d+|GalNAc\d+|GlcNAc\d+|GlcN\d+|Gluc\d+|Sulf)")
OXFORD_BODY = re.compile(r"\A(?:[A-Za-z0-9-]+|\((?:[3468](?:,[3468]){0,5}|2,[36]|Ac1?|s)\)|\[(?:[368](?:,[368]){0,3}|SO4-2)\]|,)+\Z", re.VERBOSE)
OXFORD_ALLOWED_TOKEN = re.compile(r"LacDiNAc|GalNAc|GlcNAc|GlcN|Gluc|Glc|Gal|Lac|Man|Sulf|Sg|Ga|Bi|Ac|s(?=\))|[A-Z0-9,()\[\]/-]")
_OXFORD_HARDCODED = {"M3": "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M4": "Man(a1-2/3/6)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M9": "Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M9Glc": "Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M9Gluc1": "Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M10": "Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M11": "Glc(a1-3)Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
                     "M12": "Glc(a1-2)Glc(a1-3)Glc(a1-3)Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"}
_OXFORD_MAPPING = {"A": "GlcNAc(b1-?)", "G": "Gal(b1-3/4)", "S": "Neu5Ac(a2-3/6)",
                   "Sg": "Neu5Gc(a2-3/6)", "Ga": "Gal(a1-?)", "Gal": "Gal(?1-?)", "GalNAc": "GalNAc(?1-?)",
                   "Lac": "Gal(b1-3/4)GlcNAc(b1-?)", "F": "Fuc(a1-3/4)", "LacDiNAc": "GalNAc(b1-4)GlcNAc(b1-?)"}
_OXFORD_SIALIC_MAP = {'S': 'Neu5Ac', 'Sg': 'Neu5Gc', 'SAc': 'Neu5AcOAc', 'SgAc': 'Neu5GcOAc'}
_GAG_NON_RED = {'U': 'HexA', 'D': 'L-4dThrHexA4en', 'G': 'GlcA', 'I': 'IdoA', 'g': 'Gal'}
_DELTA_UA = re.compile(r'(?:[Δ∆]-?(?:4,5-?)?(?:HexA|GlcA|IdoA|GalA|UA)|(?<![A-Za-z])(?:[Dd]elta-?|[dD])UA)p?(?![c-z])')  # the 4,5-unsaturated uronate at the non-reducing end of a lyase product: ΔUA, ΔHexA, ΔGlcA, ΔIdoA, dUA, DeltaUA
_GAG_NON_RED_SULF = {'0': '', '2': '2S'}
_GAG_HEXOSAMINE = {'A': 'GlcNAc', 'a': 'GalNAc', 'S': 'GlcNS', 'H': 'GlcN'}
_GAG_HEXOSAMINE_SULF = {'0': '', '3': '3S', '4': '4S', '6': '6S', '9': '3S6S', '10': '4S6S'}
_GLYCOCT_MONO = {'dglc': 'Glc', 'lglc': 'L-Glc', 'dgal': 'Gal', 'lgal': 'L-Gal', 'dman': 'Man', 'lman': 'L-Man', 'dgro': 'Neu', 'dido': 'D-Ido', 'lido': 'Ido',
                 'dall': 'D-All', 'lall': 'All', 'dalt': 'D-Alt', 'lalt': 'Alt', 'dgul': 'Gul', 'lgul': 'L-Gul', 'dtal': 'Tal', 'ltal': 'L-Tal',
                 'dxyl': 'Xyl', 'lxyl': 'L-Xyl', 'dara': 'D-Ara', 'lara': 'Ara', 'drib': 'Rib', 'lrib': 'L-Rib', 'dlyx': 'Lyx', 'llyx': 'L-Lyx', 'HEX': 'Hex'}  # unprefixed where the configuration is glycowork's default (smiles.ENANTIOMER)
_GLYCOCT_6DEOXY = {'Glc': 'Qui', 'L-Glc': 'L-Qui', 'Gal': 'D-Fuc', 'L-Gal': 'Fuc', 'Man': 'D-Rha', 'L-Man': 'Rha', 'Tal': '6dTal', 'L-Tal': 'L-6dTal', 'Alt': '6dAlt', 'D-Alt': 'D-6dAlt', 'Gul': '6dGul', 'L-Gul': 'L-6dGul'}
_GLYCOCT_KETOSE = {'dara': 'Fru', 'drib': 'Psi', 'dxyl': 'D-Sor', 'lxyl': 'Sor', 'dlyx': 'Tag', 'lara': 'L-Fru'}
_GLYCOCT_DIDEOXY = {('dxyl', ('3', '6')): 'Abe', ('lxyl', ('3', '6')): 'Col', ('dara', ('3', '6')): 'Tyv', ('drib', ('3', '6')): 'Par',
                    ('drib', ('2', '6')): 'Dig', ('dara', ('2', '6')): 'Oli', ('lara', ('2', '6')): 'L-Oli'}
_GLYCOCT_BASETYPE = {'Glc': ('dglc', 'HEX', 1, ''), 'Gal': ('dgal', 'HEX', 1, ''), 'Man': ('dman', 'HEX', 1, ''), 'All': ('lall', 'HEX', 1, ''),
                     'Alt': ('lalt', 'HEX', 1, ''), 'Gul': ('dgul', 'HEX', 1, ''), 'Ido': ('lido', 'HEX', 1, ''), 'Tal': ('dtal', 'HEX', 1, ''),
                     'Fuc': ('lgal', 'HEX', 1, '|6:d'), 'Rha': ('lman', 'HEX', 1, '|6:d'), 'Qui': ('dglc', 'HEX', 1, '|6:d'), 'Xyl': ('dxyl', 'PEN', 1, ''),
                     'Ara': ('lara', 'PEN', 1, ''), 'Rib': ('drib', 'PEN', 1, ''), 'Lyx': ('dlyx', 'PEN', 1, ''), 'Fru': ('dara', 'HEX', 2, '|2:keto'),
                     'Neu': ('dgro-dgal', 'NON', 2, '|1:a|2:keto|3:d'), 'Kdn': ('dgro-dgal', 'NON', 2, '|1:a|2:keto|3:d'), 'Kdo': ('dman', 'OCT', 2, '|1:a|2:keto|3:d'),
                     'Hex': ('', 'HEX', 1, '')}  # stem: (stereocode, superclass, anomeric carbon, ring-independent modifications) for writing GlycoCT
_GLYCOCT_SUB = {'n-acetyl': 'NAc', 'n-sulfate': 'NS', 'sulfate': 'OS', 'phosphate': 'OP', 'n-glycolyl': 'NGc', 'glycolyl': 'OGc', 'acetyl': 'OAc', 'methyl': 'OMe', 'amino': 'N'}  # applied in order, so n-acetyl and n-glycolyl go before acetyl and glycolyl
_WURCS_MOD = {'Br': 'Br', 'C': 'CMe', 'Cl': 'Cl', 'F': 'F', 'I': 'I', 'N': 'N', 'NC': 'NMe', 'NC=O': 'NFo',
              'NCC/3=O': 'NAc', 'NCCO/3=O': 'NGc', 'NCN/3=N': 'NAm', 'NSO/3=O/3=O': 'NS', 'OC': 'Me', 'OCC': 'Et', 'OC/2C': 'Et', 'OCCN': 'EtN',
              'OC=O': 'Fo', 'OCC/3=O': 'Ac', 'OCCO': 'Gc', 'OCCO/3=O': 'Gc', 'OCC^RC/4O/3=O': 'Lac', 'OCC^SC/4O/3=O': 'Lac', 'OC^RCO/4=O/3C': 'Lac',
              'OPO/3O/3=O': 'P', 'PO/2O/2=O': 'P', 'OP^XOCCN/3O/3=O': 'PEtN', 'OP^XOCCNC/7C/7C/3O/3=O': 'PCho', 'OP^XOPO/5O/5=O/3O/3=O': 'PP',
              'OP^XOP^XOCCN/5O/5=O/3O/3=O': 'PPEtN', 'OSO/3=O/3=O': 'S', 'S': 'SH'}  # MAP: glycowork modification; OC/2C, an oxygen bearing two carbons, was glycan_to_wurcs's ethyl up to 1.12.2 and is that of 8 GlyTouCan records (Gal3DiMe to GlyCosmos), so it stays Et
_WURCS_MODSPLIT = re.compile(r'_(?=(?:\?|\d+(?:\|\d+)*)\*)')
_WURCS_SIA_N = {'N': 'Neu', 'NCC/3=O': 'Neu5Ac', 'NCCO/3=O': 'Neu5Gc'}
_WURCS_HLOSE = str.maketrans('5678', '1234')
_WURCS_FROM_C5 = {'h221h': 'h211h'}  # alditols that WURCS numbers from C5, where its backbone score is lower, but whose glycowork name numbers them from C1: L-Ara-ol
_WURCS_MAPS = {'Ac': 'OCC/3=O', 'Me': 'OC', 'Et': 'OCC', 'EtN': 'OCCN', 'S': 'OSO/3=O/3=O', 'P': 'OPO/3O/3=O', 'PEtN': 'OP^XOCCN/3O/3=O', 'PCho': 'OP^XOCCNC/7C/7C/3O/3=O',
               'PP': 'OP^XOPO/5O/5=O/3O/3=O', 'PPEtN': 'OP^XOP^XOCCN/5O/5=O/3O/3=O', 'Gc': 'OCCO/3=O', 'Fo': 'OC=O', 'N': 'N', 'NAc': 'NCC/3=O', 'NGc': 'NCCO/3=O',
               'NS': 'NSO/3=O/3=O', 'NMe': 'NC', 'NFo': 'NC=O', 'NAm': 'NCN/3=N', 'F': 'F', 'Cl': 'Cl', 'Br': 'Br', 'I': 'I', 'SH': 'S', 'Lac': 'OC^RCO/4=O/3C'}  # glycowork modification: the MAP GlyTouCan writes for it in place of the hydroxyl
_WURCS_CARBOXYL = {'EtN': 'NCCO', 'GroN': 'NCCO/3CO'}  # glycowork modification on the carboxyl of a uronic or ulosonic acid: its MAP there, the amide of ethanolamine (GlcA6EtN) or serinol (GlcA6GroN), as smiles.py's CARBOXYL builds them
_WURCS_SCORE = ({'m': 4, 'M': 10, 'h': 6, 'c': 8, 'C': 10, '1': 10, '2': 9, '3': 10, '4': 9, 'x': 8, '5': 12, '6': 11, '7': 12, '8': 11, 'X': 10, 'o': 17, 'A': 14, 'n': 4,
                 'N': 8, 'e': 8, 'z': 7, 'f': 7, 'E': 10, 'Z': 9, 'F': 8, 'T': 10, 'K': 6, 't': 4, 'a': 17, 'u': 17},
                {'d': 4, 'C': 8, '1': 8, '2': 7, '3': 8, '4': 7, 'x': 6, '5': 10, '6': 9, '7': 10, '8': 9, 'X': 8, 'O': 17, 'e': 6, 'z': 5, 'n': 4, 'f': 4, 'E': 8, 'Z': 7, 'N': 6,
                 'F': 6, 'K': 4, 'T': 4, 'a': 17, 'U': 17})  # WURCSFramework's CarbonDescriptor scores (terminal, inner carbon), which order backbones
_WURCS_BACKBONES = {}  # (SkeletonCode, ring, amine positions): glycowork name, for every skeleton in lib, filled on the first token wurcs_tokens.json lacks
_WURCS_SKELETONS = {}  # (skeleton, D/L): (SkeletonCode, anomeric position, ring, C-branch MAPs) from wurcs_tokens.json, filled by the first glycan_to_wurcs call
_GWB_RESIDUE = re.compile(r'([\dN?](?:/[\dN?])*)([abo?][\dN?])?(?:([DL])-)?([A-Za-z0-9]+?)(?:,([pfo?]))?(?:@-?\d+s?)?')  # --6/3a2D-NeuAc,p: acceptor position(s), anomer with anomeric carbon, configuration, name, and ring, as GWSParser's residue_pattern reads them; a preferred placement (@270) is dropped
_GWB_STEMS = {s: s for s in ('Pen', 'Ara', 'Rib', 'Xyl', 'dHex', 'Fuc', 'Rha', 'Qui', 'Hex', 'Gal', 'Glc', 'Man', 'Tal', 'All', 'Fru', 'Ko', 'Neu', 'HexA', 'GalA', 'GlcA', 'IdoA', 'ManA')} | {'6dTal': 'dTal', 'Hep': 'Hept', 'Kdo': 'KDO', 'Kdn': 'KDN'}  # glycowork stems (uronic acids with their A) and GlycoWorkbench's names for them (src/conf/residue_types)
_GWB_NAMES = {v: (k[:-1] if k.endswith('A') else k, '', 'A' if k.endswith('A') else '', ()) for k, v in _GWB_STEMS.items()} | {f"{s}{n}": (s, 'N', '', (('2', 'Ac'),) if n == 'NAc' else ()) for s in ('Glc', 'Gal', 'Man', 'Hex') for n in ('N', 'NAc')} | {
    'NeuAc': ('Neu', '', '', (('5', 'Ac'),)), 'NeuGc': ('Neu', '', '', (('5', 'Gc'),)), 'MurNAc': ('Mur', '', '', (('2', 'Ac'),)), 'MeH': ('Hex', '', '', (('3', 'Me'),))}  # GlycoWorkbench's residues as (stem, amino group, uronic acid, built-in N-acyls), from which _csdb_label spells the glycowork name
_GWB_WHOLE = {'Bac': 'Bac', 'BacNAc': 'Bac2Ac4Ac'} | dict.fromkeys(('4uHexA', '4uGlcA', '4uIdoA', '4uGalA', '4uManA'), 'L-4dThrHexA4en')  # residues glycowork names whole; each 4-unsaturated uronic acid is the 4-deoxy-L-threo-hex-4-enuronic acid of glycosaminoglycan disaccharides
_GWB_GROUPS = {'S': 'S', 'P': 'P', 'Me': 'Me', 'Ac': 'Ac', 'Pyr': 'Pyr', 'PC': 'PCho', 'PEtn': 'PEtN', 'PPEtn': 'PPEtN'}  # GlycoWorkbench's substituents and their glycowork names; its NAc is an acetylated amino group
_MONO_STEM = re.compile(rf'(?:[\d?/]+[A-Za-z]+|{_MOD_NAMES})+$')  # strips trailing modifications to expose the monosaccharide stem
_KCF_NAMES = {'L4-en-thrHexA': 'L-4dThrHexA4en', 'Cym': 'Dig3Me', '2,6dribHex': 'Dig', '2,6daraHex': 'Oli', 'Formyl': 'Fo', 'Ino(acyl)-P': 'Ins', 'Ino-P': 'Ins', 'Ino': 'Ins'}  # KEGG's spellings of what glycowork calls otherwise; an inositol phospholipid counts as its inositol, as a ceramide counts as Cer
_LINEARCODE = {'G': ('Glc', '', None, 'D', 'p'), 'A': ('Gal', '', None, 'D', 'p'), 'GN': ('Glc', '', (2, 'Ac'), 'D', 'p'), 'AN': ('Gal', '', (2, 'Ac'), 'D', 'p'), 'M': ('Man', '', None, 'D', 'p'),
               'NN': ('Neu', '', (5, 'Ac'), 'X', 'p'), 'NJ': ('Neu', '', (5, 'Gc'), 'X', 'p'), 'N': ('Neu', '', None, 'X', 'p'), 'K': ('Kdn', '', None, 'X', 'p'), 'W': ('Kdo', '', None, 'X', 'p'),
               'L': ('Gal', 'A', None, 'D', 'p'), 'I': ('Ido', 'A', None, 'L', 'p'), 'H': ('Rha', '', None, 'L', 'p'), 'F': ('Fuc', '', None, 'L', 'p'), 'X': ('Xyl', '', None, 'D', 'p'),
               'B': ('Rib', '', None, 'D', 'p'), 'R': ('Ara', '', None, 'L', 'f'), 'U': ('Glc', 'A', None, 'D', 'p'), 'O': ('All', '', None, 'D', 'p'), 'P': ('Api', '', None, 'D', 'f'),
               'E': ('Fru', '', None, 'D', 'f'), 'Z': ('Hex', '', None, '?', 'p'), 'ZN': ('Hex', '', (2, 'Ac'), '?', 'p')}  # LinearCode residues (Banin et al. 2002; Hex and HexNAc as GlycanFormatConverter and GlycomeAtlas write them) as (stem, uronic acid, built-in N-acyl, configuration and ring a bare code means), in the frequency order that decides which branch continues the main chain
_LINEARCODE_GROUPS = {'S': 'S', 'P': 'P', 'T': 'Ac', 'ME': 'Me', 'PC': 'PCho', 'PE': 'PEtN', 'PYR': 'Pyr', 'EP': 'Aep'}  # LinearCode's O-substituents and their glycowork names; its N, Q, and NS are an amino group that is acetylated, free, or sulfated
_LINEARCODE_TOKEN = re.compile(r"(?P<code>NN|NJ|NG|GN|AN|ZN|[GAMNKWLIHFXBRUOPEZ])(?P<sigil>['^~])?(?:\[(?P<mods>[^\]]*)\])?(?P<anomer>[abx?o])?(?P<pos>\d+(?:/\d+)*|\?)?|[()]")  # a residue: code, ' for the other configuration, ^ for the other ring, ~ for both, its modifications, anomer, and acceptor position; or a branch
_GLYSEEKER_MAPPING = {')': '[', '(': ']', 'G': 'Glc(a', 'A': 'Gal(b', 'Y': 'GlcNAc(b', 'M': 'Man(a', 'X': 'Xyl(b', 'F': 'Fuc(a', 'L': 'Gal(b', 'V': 'GalNAc(b',
                      'S': 'Neu5Ac(a'}
_PGLYCO_TREE = re.compile(r'\([HNAGF()]+\)')
_PGLYCO_MONO = {'H': 'Hex', 'N': 'HexNAc', 'A': 'Neu5Ac', 'G': 'Neu5Gc', 'F': 'Fuc'}  # fallback for tokens in biosynthetically impossible positions
_PGLYCO_RULES = {('core0', 'N'): ('GlcNAc', 'b1-4', 'core1'), ('core0', 'F'): ('Fuc', 'a1-6', 'end'),
                 ('core1', 'H'): ('Man', 'b1-4', 'bman'), ('core1', 'F'): ('Fuc', 'a1-3', 'end'),
                 ('bman', 'H'): ('Man', 'a1-3/6', 'arm'), ('bman', 'N'): ('GlcNAc', 'b1-4', 'end'),
                 ('arm', 'H'): ('Man', 'a1-2/3/6', 'arm'), ('arm', 'N'): ('GlcNAc', 'b1-2', 'ant'),
                 ('ant', 'H'): ('Gal', 'b1-3/4', 'gal'), ('ant', 'F'): ('Fuc', 'a1-3/4', 'end'),
                 ('ant', 'N'): ('GalNAc', 'b1-4', 'gal'), ('ant', 'A'): ('Neu5Ac', 'a2-6', 'sia'),
                 ('ant', 'G'): ('Neu5Gc', 'a2-6', 'sia'), ('gal', 'H'): ('Gal', 'a1-3', 'gal'),
                 ('gal', 'N'): ('GlcNAc', 'b1-3', 'ant'), ('gal', 'F'): ('Fuc', 'a1-2', 'end'),
                 ('gal', 'A'): ('Neu5Ac', 'a2-3/6', 'sia'), ('gal', 'G'): ('Neu5Gc', 'a2-3/6', 'sia'),
                 ('sia', 'A'): ('Neu5Ac', 'a2-8', 'sia'), ('sia', 'G'): ('Neu5Gc', 'a2-8', 'sia')}
_PGLYCO_REPEAT = {('core0', 'F'): 'a1-3', ('arm', 'N'): 'b1-4/6'}  # linkage for the second occurrence of a token in the same position
_STRUCGP_CODE = re.compile(r'A[1-5](?:[B-Z][1-5]|[a-y])*a')  # StrucGP structure coding: an uppercase letter opens a residue at that depth (A = reducing end), its digit names it, the lowercase letter closes it
_STRUCGP_TOKEN = {'1': 'H', '2': 'N', '3': 'A', '4': 'G', '5': 'F'}  # StrucGP's 1 Hex, 2 HexNAc, 3 NeuAc, 4 NeuGc, 5 dHex as the pGlyco tokens whose position rules they share
_CSDB_AC_12 = re.compile(r'^Ac\(\??1-2\)')
_CSDB_N_TO_NAC = re.compile(r'N(?=[^A-Za-z]|$)')
FLOATY_ALT = re.compile(r'\{([^{}]*)\}')
GLYCOFORM_ID = re.compile(r'(.*_\d+(?:[+/]\d+)*)_(.+)', re.S)  # protein_site_glycan with the last all-numeric field (joint '31+40', ambiguous '226/229') as the site, so a motif name with underscores ('Terminal_LacNAc_type2') stays whole after it
# PDB Chemical Component Dictionary codes, the GLYCAM residue names GlycoShape writes where no such code exists (e.g., 5AD, ZOA), and glycontact's merged codes for modified residues (e.g., NAG6SO3) to IUPAC monosaccharide with anomeric state, used by glycontact and draw_chem3d
PDB_TO_IUPAC = {'NDG': 'GlcNAc(a', 'NAG': 'GlcNAc(b', 'MAN': 'Man(a', 'BMA': 'Man(b', 'AFL': 'Fuc(a', 'MBG': 'Gal1Me(b', 'AMG': 'Gal1Me(a', 'MMA': 'Man1Me(a', '2F8': 'GlcNAc1Me(a',
                'FUC': 'Fuc(a', 'FUL': 'Fuc(b', 'FCA': 'D-Fuc(a', 'FCB': 'D-Fuc(b', '0FA': 'D-Fuc(a', 'GYE': 'D-Fucf(b', 'M6P': 'Man6P(a', 'MAG': 'GlcNAc1Me(b', 'SGA': 'Gal3S(b', 'SEJ': 'D-Ara(b', '64K': 'D-Ara(a',
                'GAL': 'Gal(b', 'GLA': 'Gal(a', 'GIV': 'L-Gal(b', 'GZL': 'Galf(b', '2kA': 'L-Gul(a', '2kB': 'L-Gul(b', '0mA': 'L-Man(a', 'GYP': 'Glc1Me(a', 'MFU': 'Fuc1Me(a', 'MFB': 'Fuc1Me(b', 'MNA': 'Neu2Me5Ac(a',
                'GLC': 'Glc(a', '0WB': 'ManNAc(b', 'ZAD': 'D-Araf(a', '0aD': 'Araf(a', '2aD': 'Araf(a', '3aD': 'Araf(a', 'YIO': 'Gal1S(b', 'BDF': 'Fru(b', 'RIP': 'Rib(b',
                'IDR': 'IdoA(a', 'RAM': 'Rha(a', 'RHM': 'Rha(b', 'RM4': 'Rha(b', 'XXR': 'D-Rha(a', '0aU': 'Araf(b', '2aU': 'Araf(b', '3aU': 'Araf(b', 'ZaU': 'Araf(b', 'TYV': 'Tyv(a', 'ABE': 'Abe(a', 'ARW': 'D-Ara1Me(b',
                '0AU': 'D-Araf(b', '2AU': 'D-Araf(b', '3AU': 'D-Araf(b', '0AD': 'D-Araf(a', '2AD': 'D-Araf(a', '3AD': 'D-Araf(a', '5AD': 'D-Araf(a', '3HA': 'D-Rha(a', 'ARB': 'D-Ara(b', 'MUR': 'MurNAc(b', 'MGC': 'GalNAc1Me(a', 'GXL': 'L-Gal(a',
                'A2G': 'GalNAc(a', 'NGA': 'GalNAc(b', 'YYQ': 'L-GlcNAc(a', 'XYP': 'Xyl(b', 'XYS': 'Xyl(a', 'WOA': 'GalA(a', '3OA': 'GalA(a', 'TOA': 'GalA(a', 'GCV': 'GlcA4Me(a', 'VDV': 'D-Allf(a', 'VDS': 'D-Allf(b',
                'XYZ': 'Xylf(b', '1CU': 'Fruf(b', '0CU': 'Fruf(b', '4CD': 'Fruf(a', '1CD': 'Fruf(a', 'LXC': 'L-Xyl(b', 'HSY': 'L-Xyl(a', 'SIA': 'Neu5Ac(a', 'SLB': 'Neu5Ac(b', 'FRU': 'Fruf(b', 'AHR': 'Araf(a', '2GS': 'Gal2Me(a',
                'NGC': 'Neu5Gc(a', 'NGE': 'Neu5Gc(b', 'BDP': 'GlcA(b', 'GCU': 'GlcA(a', 'VYS': 'GlcNS(a', '0YS': 'GlcNS(a', '4YS': 'GlcNS(a', '6YS': 'GlcNS(a', 'UYS': 'GlcNS(a', 'QYS': 'GlcNS(a', 'GCS': 'GlcN(b',
                'PA1': 'GlcN(a', 'ROH': ' ', 'BGC': 'Glc(b', '0OA': 'GalA(a', '4OA': 'GalA(a', '4OB': 'GalA(b', 'ZOA': 'GalA(a', 'BCA': '2-4-diacetimido-2-4-6-trideoxyhexose(a', 'BTR': 'QuiNAc4NAc(b', 'ASO': '1,5-Anhydro-Glc-ol(?', 'L6N': 'Glc6Me(?', 'BM3': 'ManNAc(a',
                "NAG6SO3": "GlcNAc6S(b", "NDG6SO3": "GlcNAc6S(a", "GLC4SO3": "Glc4S(a", "NGA4SO3": "GalNAc4S(b", 'A2G4SO3': 'GalNAc4S(a', "IDR2SO3": "IdoA2S(a", '289': 'DDManHep(a',
                "BDP3SO3": "GlcA3S(b", "BDP2SO3": "GlcA2S(b", "GCU2SO3": "GlcA2S(a", "SIA9ACX": "Neu5Ac9Ac(a", "MAN2MEX": "Man2Me(a", "MAN3MEX": "Man3Me(a", '5N6': 'Neu5Ac9Ac(a', 'PKM': 'Neu4Ac5Ac(a', 'GMH': 'LDManHep(a',
                "SIA9MEX": "Neu5Ac9Me(a", "NGC9MEX": "Neu5Gc9Me(a", "BDP4MEX": "GlcA4Me(b", "GAL6SO3": "Gal6S(b", "NDG3SO3": "GlcNAc3S(a", "TOA2SO3": "GalA2S(a", "ZOA2SO3": "GalA2S(a", 'GN1': 'GlcNAc1P(a',
                "NAG6PCX": "GlcNAc6PCho(b", "UYS6SO3": "GlcNS6S(a", 'VYS3SO3': 'GlcNS3S6S(a', 'VYS6SO3': 'GlcNS3S6S(a', "QYS3SO3": "GlcNS3S6S(a", "QYS6SO3": "GlcNS3S6S(a", "4YS6SO3": "GlcNS6S(a", "6YS6SO3": "GlcNS6S(a",
                "FUC2MEX3MEX4MEX": "Fuc2Me3Me4Me(a", "QYS3SO36SO3": "GlcNS3S6S(a", "VYS3SO36SO3": "GlcNS3S6S(a", "NDG3SO36SO3": "GlcNAc3S6S(a", "RAM2MEX3MEX": "Rha2Me3Me(a", "RAM2ACX": "Rha2Ac(a",
                "SIO": "Neu4Ac5Ac9Ac(a", "1GN": "GalN(b", "KD5": "4,7-Anhydro-Kdof(a", "BDR": "Ribf(b", "G1P": "Glc1P(a", "3LJ": "GlcN6S(a", "SGN": "GlcNS6S(a", "95Z": "ManN(a", "ADA": "GalA(a",
                "GTR": "GalA(b", "3MG": "Glc3Me(b", "ZB1": "Glc3Me(a", "NGS": "GlcNAc6S(b", "ANA": "Neu2Me4Ac5Ac(a", "M6D": "Man6P(b", "G6S": "Gal6S(b", "GL0": "Gul(b", "ZEL": "D-Alt1Me(b", "EGA": "Gal1Et(b",
                "ARA": "Ara(a", "2FG": "Gal2F(b", "MN0": "Neu2Me5Gc(a", "PZU": "Par(a", "A1Q": "LDManHepOMe(a", "GQ1": "Glc4S(a", "G4S": "Gal4S(b", "6S2": "GlcNAc1Me6S(b", "6C2": "GlcNAcA1Me(b",
                "X6X": "GalN(a", "TVD": "GlcNAc1NAc(b", "MJJ": "Neu2Me5Ac9Ac(a", "K5B": "4,7-Anhydro-Kdof(b", "GAL3SO3": "Gal3S(b", "GAL3SO36SO3": "Gal3S6S(b", "GAL4SO36SO3": "Gal4S6S(b", "GAL4SO3": "Gal4S(b",
                "A2G6SO3": "GalNAc6S(a", "GLC6SO3": "Glc6S(a", "0KN": "Kdn(a", "0eB": "Alt(b", "0bA": "Sor(a", "0JA": "Tag(a", "0NB": "D-All(b", 'FUC2MEX': 'Fuc2Me(a', 'FUC3MEX': 'Fuc3Me(a', 'FUC4MEX': 'Fuc4Me(a',
                'RAM2MEX': 'Rha2Me(a', 'RAM3MEX': 'Rha3Me(a', 'FUC2MEX3MEX': 'Fuc2Me3Me(a', 'FUC2MEX4MEX': 'Fuc2Me4Me(a', 'FUC3MEX4MEX': 'Fuc3Me4Me(a', '0WA': 'ManNAc(a', '0RU': 'Ribf(a',
                '0QB': 'Qui(b', '0PD': 'Psif(a', '0DA': 'Lyx(a', '0kB': 'L-Gul(b', '0tA': 'L-Tal(a', 'NBG': 'GlcNAc(b', 'KDO': 'Kdo(a', '0KO': 'Kdo(a', '4aA': 'Ara(a', "UYS6SO36SO3": "GlcNS6S(a", "IDR2SO32SO3": "IdoA2S(a",
                "BGC6SO3": "Glc6S(b", "NGA3SO3": "GalNAc3S(b", "NGA6SO3": "GalNAc6S(b", "NGA4SO36SO3": "GalNAc4S6S(b", "GAL3SO34SO3": "Gal3S4S(b",
                "ZaD": "Araf(a", "5AU": "D-Araf(b", "3BC": "2-4-diacetimido-2-4-6-trideoxyhexose(a", "0eA": "Alt(a", "0NA": "D-All(a", "0CD": "Fruf(a", "0OB": "GalA(b", "0uB": "IdoA(b",
                "0kA": "L-Gul(a", "0tB": "L-Tal(b", "0SB": "Neu5Ac(b", "8SB": "Neu5Ac(b", "0PU": "Psif(b", "0QA": "Qui(a", "0RD": "Ribf(a", "0bB": "Sor(b", "0JB": "Tag(b"}


def rescue_glycans(func: Callable  # Function to wrap, taking its glycan(s) as first parameter
                   ) -> Callable:  # Wrapped function handling formatting issues
    "Decorator for handling malformed glycan sequences"
    name = next(iter(inspect.signature(func).parameters))

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            # Every decorated function takes its glycan(s) first, positionally or by name; other string arguments (edge_type, feature_set, ...) are never glycans
            x = args[0] if args else kwargs.get(name)
            if isinstance(x, str):
                rescued = canonicalize_iupac(x)
            elif isinstance(x, (list, tuple, set, frozenset)) and x and all(isinstance(a, str) for a in x):
                rescued = [canonicalize_iupac(a) for a in x]
            else:
                raise
            if rescued == (
            x if isinstance(x, str) else list(x)):  # nothing to rescue, so the error was not a formatting problem
                raise
        return func(rescued, *args[1:], **kwargs) if args else func(**kwargs | {
            name: rescued})  # outside the except, so a remaining error is not chained onto the one that was rescued

    return wrapper


def parse_floating_bit(bit: str # Content of one {...} floating bit, without braces
                       ) -> tuple[str, dict[str, str]]: # (shared fragment with merged linkage, {linkage: anchor motif})
    "Split an anchored floating bit into its shared fragment and its linkage->anchor options"
    alts = [a for a in bit.split('|') if a]
    if not any('^' in a for a in alts):
        return bit, {}
    from glycowork.motif.graph import _glycan_graph_int, _descendants, graph_to_string
    fragments, links, anchors = set(), set(), {}
    for a in alts:
        marked = [i for i, x in enumerate(min_process_glycans([a])[0]) if x.endswith('^')]
        if len(marked) != 1:
            raise ValueError(f"Every floating-bit alternative needs exactly one '^' marking the uncertain residue: {a}")
        g = _glycan_graph_int(a.replace('^', ''))
        floating = _descendants(g, marked[0]) | {marked[0]}
        link = next(iter(g.pred[marked[0]]))
        linkage = g.nodes[link]['string_labels']
        fragments.add(graph_to_string(g.subgraph(floating)))
        links.add(linkage)
        if (parent := next(iter(g.pred[link]), None)) is not None:
            context = g.subgraph(set(g) - floating - {link})
            anchors[linkage] = graph_to_string(context.with_attr('string_labels', {parent: context.nodes[parent]['string_labels'] + '^'}))
    if len(fragments) > 1:
        raise ValueError(f"All alternatives of a floating bit must share the same fragment: {bit}")
    prefixes = {l[:l.index('-')] for l in links}
    positions = sorted({p for l in links for p in l[l.index('-') + 1:].split('/')})
    merged = f"{prefixes.pop() if len(prefixes) == 1 else '?1'}-{'?' if '?' in positions else '/'.join(positions)}"
    return f"{fragments.pop()}({merged})", anchors


def min_process_glycans(glycan_list: str | list[str] # Glycan(s) in IUPAC-condensed format
                        ) -> list[list[str]]: # List of glycoletter lists
    "Convert list of glycans into a nested lists of glycoletters"
    if isinstance(glycan_list, str):
        glycan_list = [glycan_list]
    glycan_list = [(FLOATY_ALT.sub(lambda m: '{' + parse_floating_bit(m.group(1))[0] + '}', k) if '^' in k else k) if isinstance(k, str) else '' for k in glycan_list]
    return [
        [x for x in k.replace('[', '').replace(']', '').replace('{', '(').replace('}', ')').replace(')', '(').split('(')
         if x] for k in glycan_list]


def get_lib(glycan_list: str | list[str] # Glycan(s) in IUPAC-condensed nomenclature
            ) -> dict[str, int]: # Dictionary of glycoletter:index mappings
    "Returns dictionary mapping glycoletters to indices"
    # Convert to glycoletters & flatten & get unique vocab
    lib = sorted(set(unwrap(min_process_glycans({glycan_list} if isinstance(glycan_list, str) else set(glycan_list)))))
    # Convert to dict
    return {k: i for i, k in enumerate(lib)}


@lru_cache(maxsize = 128)
def _glycoletters(glycans: tuple[str, ...] # Glycans in IUPAC-condensed nomenclature
                  ) -> tuple[str, ...]: # Sorted unique glycoletters, as get_lib orders them
    "Cached get_lib vocabulary, since GlycoDraw expands lib by the same sugar_dict keys on every drawing"
    return tuple(get_lib(list(glycans)))


def expand_lib(libr_in: dict[str, int], # Existing dictionary of glycoletter:index
               glycan_list: str | list[str]  # Glycan(s) in IUPAC-condensed nomenclature
               ) -> dict[str, int]:  # Updated dictionary with new glycoletters
    "Updates libr with newly introduced glycoletters"
    libr = dict(libr_in)
    for k in _glycoletters((glycan_list,) if isinstance(glycan_list, str) else tuple(glycan_list)):
        if k not in libr:
            libr[k] = len(libr)
    return libr


def in_lib(glycan: str, # Glycan in IUPAC-condensed nomenclature
           libr: dict[str, int] # Dictionary of glycoletter:index
           ) -> bool: # True if all glycoletters are in libr
    "Checks whether all glycoletters of glycan are in libr"
    glycan = min_process_glycans([glycan])[0]
    return libr.keys() >= set(glycan)  # issubset would first copy every key of libr into a new set


@lru_cache(maxsize = None)
def _possible_linkages(wildcard: str, # Pattern to match, ? can be wildcard
                       linkage_list: tuple[str, ...] # Linkages to search, as a hashable tuple
                       ) -> frozenset[str]: # Matching linkages
    "Cached core of get_possible_linkages; both arguments must be hashable"
    if '/' in wildcard:
        if '-' not in wildcard:
            raise ValueError(f"'{wildcard}' is not a valid linkage; alternative positions are written like a2-3/6.")
        prefix = wildcard[:wildcard.index('-')].replace('?', '[ab?]')
        numbers = re.search(r'-(\d+(?:/\d+)*)', wildcard).group(1).split('/')
        pat = re.compile(f"^{prefix}-({('|'.join(numbers))}|\\?)$")
        return frozenset({l for l in linkage_list if pat.fullmatch(l)} | \
            ({f"{wildcard[:wildcard.index('-')]}-{'/'.join(sorted(combo))}"
              for combo in combinations(numbers, r = 2)} if len(numbers) > 2 else set()))
    pat = re.compile(f"^{wildcard.replace('?', '[ab1-9?]')}$")
    return frozenset(l for l in linkage_list if pat.fullmatch(l))


_LINKAGES_TUPLE = tuple(linkages)


def get_possible_linkages(wildcard: str, # Pattern to match, ? can be wildcard
                          linkage_list: list[str] = linkages # List of linkages to search
                          ) -> frozenset[str]: # Matching linkages
    "Retrieves all linkages that match a given wildcard pattern"
    return _possible_linkages(wildcard, _LINKAGES_TUPLE if linkage_list is linkages else tuple(linkage_list))


def get_possible_monosaccharides(wildcard: str # Monosaccharide type; options: Hex, HexNAc, HexN, dHex, dHexNAc, Sia, HexA, Pen, HexOS, HexNAcOS, or one of them with a modification or as an alditol (HexOP, HexNAc-ol)
                                 ) -> frozenset[str]: # Matching monosaccharides
    "Retrieves all matching common monosaccharides of a type"
    if '/' in wildcard:
        if m := re.fullmatch(r'(.*?)(\d+(?:/\d+)+)(\D*)', wildcard):
            return frozenset(f"{m.group(1)}{p}{m.group(3)}" for p in m.group(2).split('/'))
        return frozenset(wildcard.split('/'))
    if wildcard not in _WILDCARD_MONO and (m := CLASS_FORM.fullmatch(wildcard)):
        return frozenset(x + m[2] for x in _WILDCARD_MONO[m[1]])
    return frozenset(_WILDCARD_MONO.get(wildcard, ()))


def de_wildcard_glycoletter(glycoletter: str # Monosaccharide or linkage with wildcards
                            ) -> str: # Specific glycoletter instance
    "Retrieves a random specified instance of a general type (e.g., 'Gal' for 'Hex')"
    if ('?' in glycoletter or '/' in glycoletter) and re.search(r'-[\d?]', glycoletter):
        return choice(
            sorted(k for k in get_possible_linkages(glycoletter) if '?' not in k and '/' not in k) or [glycoletter])
    elif (glycoletter in _WILDCARD_MONO or '/' in glycoletter) and (monos := get_possible_monosaccharides(glycoletter) - {glycoletter}):
        # a class wildcard draws one of its common members as written, as the rare stereoisomers (Tal for Hex), the furanoses and ketoses (Araf, Fru) and the rarer enantiomers (L-Gal) only count to it; alternatives (Tal/Gul) draw any;
        # a class with a modification or as an alditol (HexOP, Hex-ol) stays as it is
        return choice(sorted(m for m in monos if '/' in glycoletter or (m[:2] not in ('D-', 'L-') and m.removesuffix('OS') not in loader.RARE_STEREOISOMERS | _OTHER_FORM_NAMES)))
    else:
        return glycoletter


def bracket_removal(glycan_part: str # Residual part of glycan from glycan_to_graph
                    ) -> str: # Glycan part without interfering branches
    "Iteratively removes (nested) branches between start and end of glycan_part"
    regex = re.compile(r'\[[^\[\]]+\]')
    while regex.search(glycan_part):
        glycan_part = regex.sub('', glycan_part)
    return glycan_part


def presence_to_matrix(df: pd.DataFrame, # DataFrame with glycan occurrence
                       glycan_col_name: str = 'glycan', # Column name for glycans
                       label_col_name: str = 'Species' # Column name for labels
                       ) -> pd.DataFrame: # Matrix with labels as rows and glycan occurrences as columns
    "Converts a dataframe with glycan occurrence to absence/presence matrix"
    # Create a grouped dataframe where we count the occurrences of each glycan in each species group
    return df.groupby([label_col_name, glycan_col_name]).size().unstack(fill_value = 0).sort_index().sort_index(axis = 1)


def get_matching_indices(
        line: str, # Input string to search
        opendelim: str = '(', # Opening delimiter
        closedelim: str = ')' # Closing delimiter
) -> Generator[tuple[int, int, int], None, None]: # Yields (start pos, end pos, nesting depth)
    "Finds matching pairs of delimiters in a string, handling nested pairs and returning positions and depth; ref: https://stackoverflow.com/questions/5454322/python-how-to-match-nested-parentheses-with-regex"
    stack = []
    for m in re.finditer(f'[{re.escape(opendelim)}{re.escape(closedelim)}]', line):
        pos = m.start()
        if pos > 0 and line[pos-1] == '\\':
            # Skip escape sequence
            continue
        c = line[pos]
        if c == opendelim:
            stack.append(pos)
        elif c == closedelim and stack:
            yield (stack.pop() + 1, pos, len(stack))
        elif c == closedelim:
            warnings.warn(f"Encountered an extraneous closing '{closedelim}' at pos {pos}: '{line[pos:]}'",
                          stacklevel = 2)
    if stack:
        warnings.warn(f"Unmatched opening '{opendelim}' at positions {stack}", stacklevel = 2)


def enforce_class(glycan: str, # Glycan in IUPAC-condensed nomenclature
                  glycan_class: str, # Glycan class (O, N, free, or lipid)
                  conf: float | None = None, # Prediction confidence to override class
                  extra_thresh: float = 0.3 # Threshold to override class
                  ) -> bool: # True if glycan is in glycan class
    "Determines whether glycan belongs to a specified class"
    if glycan_class not in _CLASS_POOLS:
        return False
    glycan = glycan[:-3] if glycan.endswith('-ol') else glycan[:-4] if glycan.endswith('1Cer') else glycan
    truth = bool(re.search(f"({_CLASS_POOLS[glycan_class]})$", glycan))
    if truth and glycan_class in {'free', 'lipid', 'O'}:
        truth = not (re.search(r'(GlcNAc\(b1-4\)GlcNAc|\[Fuc\(a1-6\)]GlcNAc|Man\(b1-4\)GlcNAc)$', glycan) or _N_CORE_BRANCHED.search(glycan))
    return conf > extra_thresh if not truth and conf is not None else truth


def get_class(glycan: str # Glycan in IUPAC-condensed nomenclature
              ) -> str: # Glycan class (repeat, O, N, free, lipid, lipid/free, or empty)
    "Determines glycan class"
    if glycan.startswith('['):
        return 'repeat'
    glycan = re.sub(r'1(?:Ser|Thr|Asn)$', '', glycan)  # an amino-acid aglycone, as canonicalize_iupac keeps it (GalNAc1Ser, GlcNAc1Asn), leaves the class as it is
    if glycan.endswith('-ol'):
        return 'free'
    if glycan.endswith(('1Cer', 'Ins')):
        return 'lipid'
    # (an N-glycan cut by an endoglycosidase, or freed in the cytosol, keeps one GlcNAc of its chitobiose core: Man(b1-4)GlcNAc, which no O-glycan ends in)
    if glycan.endswith(('GlcNAc(b1-4)GlcNAc', '[Fuc(a1-6)]GlcNAc', '[Fuc(a1-3)]GlcNAc', 'Man(b1-4)GlcNAc')) or _N_CORE_BRANCHED.search(glycan):
        return 'N'
    # (an anhydro sugar is no O-glycan's first residue: 2,5-anhydromannose is what nitrous acid leaves of a glucosamine, 3,6-anhydrogalactose a residue of agarose and carrageenan)
    if re.search(r'(?<!Anhydro-)(?<!Anhydro-[DL]-)(GalNAc|GalNAcOS|GalNAc[46]S|Man|Fuc|Gal|GlcNAc|GlcNAcOS|GlcNAc6S)$', glycan):
        return 'O'
    if re.search(r'(?:Gal(?:[36O]S)?\(b1-4\)(?:\[Fuc\(a1-3\)\])?|Fuc\(a1-3\)\[Gal(?:[36O]S)?\(b1-4\)\])Glc(?:[36O]S)?$', glycan):
        return 'lipid/free'
    return ''


def canonicalize_composition(comp: str | dict[str, int], # Composition in Hex5HexNAc4Fuc1Neu5Ac2 or H5N4F1A2 format, or as a dict (e.g., {'Hex': 5})
                             as_string: bool = False, # Whether to return canonical shorthand string (e.g., "H5N4F1A2") instead of dictionary
                             strict: bool = False, # Whether to raise a ValueError for any residue that is no glycowork composition component with a mass (e.g., a peptide modification like 'Oxidation', or 'Galb' from a sequence); without it, an IUPAC-condensed sequence is read as its composition
                             string_format: str = 'shorthand' # String written with as_string: 'shorthand' (H5N4F1A2), 'byonic' (HexNAc(4)Hex(5)Fuc(1)NeuAc(2), the glycan database format of Byonic and MSFragger-Glyco), or 'glycresoft' ({Fuc:1; Hex:5; HexNAc:4; Neu5Ac:2})
                             ) -> dict[str, int] | str: # Dictionary of monosaccharide:count, or canonical string if as_string
    "Converts composition from any common format to standardized dictionary or canonical shorthand string"
    if not strict and isinstance(comp, str) and _IUPAC_LINKAGE.search(comp):
        # A glycan sequence determines its composition, but read as residue tokens it became {'Galb': 1, '-': 4, 'GlcNAc': 1}; one glycan_to_composition cannot read is left to the residue reader, and strict, which tells compositions from everything else, still rejects sequences
        from glycowork.motif.tokenization import glycan_to_composition  # tokenization imports this module at load time
        try:
            comp = glycan_to_composition(comp)
        except Exception:
            pass
    if isinstance(comp, dict):
        # A dict, e.g., from glycan_to_composition, gets the same key aliases as a string, but a formula key like '-H2O' or '+N3' stays whole
        pairs = [(k, int(v)) for k, v in comp.items()]
    else:
        if '[' in comp:  # GlyHunter writes a derivatized sialic acid with its mass shift, NeuAc[+13.0316](2), which names its linkage like the E and L codes
            from glycowork.motif.tokenization import SIALIC_PRODUCTS, SIALIC_DERIVATIZATIONS, calculate_adduct_mass  # tokenization imports this module at load time
            # a method with one product for both linkages (glycoqueuing's d0-anilide) does not tell the linkage, so its shift names none
            shifts = [(sum(calculate_adduct_mass(f) for f in SIALIC_PRODUCTS[p]), i) for pair in SIALIC_DERIVATIZATIONS.values() if pair[0] != pair[1] for i, p in enumerate(pair)]
            comp = re.sub(r'Neu5?([AG])c\[([+-]?[\d.]+)\]', lambda m: next(((('E', 'L') if m[1] == 'A' else ('Ge', 'Gl'))[i] for d, i in shifts if abs(d - float(m[2])) < 0.01), m[0]), comp)
        comp = re.sub(r'\[[+-]?[\d.]+\](?!\s*$)|\([+-][\d.]+\)|\^[A-Za-z]+|\$\S*$', '', _COMP_ADDUCT.sub('', _COMP_MASS_SUFFIX.sub('', comp))).strip()  # GlyHunter's derivatized NeuAc[+13.0316], a mass after an adduct as in Ammonium(+17), GlycReSoft's permethylated Hex^Me and reducing-end $C1H4
        fields = re.split(r'[\s_,;]+', comp)
        if comp.isdigit() or (len(fields) > 1 and all(f.isdigit() for f in fields)):
            # Positional: "5421" (one digit per residue), or "5_4_2_1", "5 4 2 0 1" (pGlyco Glycan(H,N,A,G,F)), "5,4,2,1"
            if comp.isdigit() and len(comp) != 4:
                raise ValueError(
                    f"'{comp}' is an all-digit composition, read positionally as Hex/HexNAc/Neu5Ac/dHex, so it needs exactly four digits; spell it out (e.g., 'Hex5HexNAc4Neu5Ac2Fuc1') when a count reaches 10.")
            fields = list(comp) if comp.isdigit() else fields
            if len(fields) not in (4, 5):
                raise ValueError(
                    f"'{comp}' is a positional composition, read as Hex/HexNAc/Neu5Ac/dHex or Hex/HexNAc/Neu5Ac/Neu5Gc/dHex, so it needs exactly four or five fields.")
            pairs = zip(
                ("Hex", "HexNAc", "Neu5Ac", "dHex") if len(fields) == 4 else ("Hex", "HexNAc", "Neu5Ac", "Neu5Gc",
                                                                              "dHex"), map(int, fields))
        elif comp[:1].isdigit() or re.search(r'\d_\d', comp):
            raise ValueError(
                f"'{comp}' is neither a positional composition of four or five numbers nor residues each followed by their count (e.g., 'Hex5HexNAc4'); from a glycoproteomics label like 'P00533_352_H5N2', pass only the composition part.")
        else:
            # Byonic HexNAc(4)Hex(5), GlycoMod (Hex)2 + (Man)3(GlcNAc)2, GlycReSoft {Hex:5; HexNAc:4; @sulfate:1}, FragPipe HexNAc-4_Hex-5; a residue without a count occurs once
            if not _IUPAC_LINKAGE.search(comp) and re.search(r'(?:\+|\d\)?\s*-)\s*\d[\d.]*(?![\w.])', comp):  # a signed number is a residual mass, whose digits would otherwise join the last count ('H5N4+42' read as HexNAc 442)
                raise ValueError(f"'{comp}' carries a mass delta, which no composition expresses; pass the composition without it.")
            # a formula key is written in parentheses with its count after them, (-H2O)1 or (+N3)2, since a bare -H2O1 or +N32 has no boundary between formula and count
            formulas = [(f, int(num) if num else 1) for f, num in re.findall(r'\(([+-](?:[A-Z][a-z]?\d*)+)\)(\d*)', comp)]
            comp = re.sub(r'\([+-](?:[A-Z][a-z]?\d*)+\)\d*', '', comp)
            comp = multireplace(re.sub(r'(?<=[A-Za-z)])-(?=\d)', '', re.sub(r'NH4(?!\d)', 'Ammonium', comp)),  # NH4(1), (NH4)1, NH4:1, whose 4 is no count
                                {"Neu5Ac": "NeuAc", "Neu5Gc": "NeuGc", "Neu5Az": "NeuAz", "Neu5Gly": "NeuGly", "SO3": "Sulf", "PO3": "Phos", "@sulfate": "Sulf",
                                 "@phosphate": "Phos", "@acetyl": "Ac", "@methyl": "Me",
                                 '(': '', ')': '', ' ': '', '+': '', '{': '', '}': '', ':': '', ';': '', ',': '',
                                 '_': ''})
            pairs = [(code, int(num) if num else 1) for code, num in _COMP_TOKEN.findall(comp)] + formulas
    comp_dict, explicit_sulfate = {}, 0
    for code, num in pairs:
        name = _CODE_TO_NAME.get(code, code)
        comp_dict[name] = comp_dict.get(name, 0) + num
        if code in _SULFATE_CODES:
            explicit_sulfate += num
    total_sulfate = explicit_sulfate + comp_dict.pop('Sulf', 0)
    if total_sulfate:
        sialic = comp_dict.get('S', 0) - explicit_sulfate
        if sialic > 0:
            comp_dict['Neu5Ac'] = sialic + comp_dict.get('Neu5Ac', 0)
        comp_dict['S'] = total_sulfate
    comp_dict = {k: v for k, v in comp_dict.items() if v and k not in _ADDUCTS}  # a sodiated or ammoniated ion of a glycan has that glycan's composition
    if strict:  # any word parses as a residue ('Oxidation' -> {'Oxidation': 1}); formula keys ('-H2O', '+N3') are valid, a bare '-' from a sequence is not
        from glycowork.motif.tokenization import _VALID_COMPONENTS  # tokenization imports this module at load time, so a module-level import is circular
        if unknown := [k for k in comp_dict if k not in _VALID_COMPONENTS and not re.fullmatch(r'[+-](?:[A-Z][a-z]?\d*)+', k)]:
            raise ValueError(f"{comp!r} contains {unknown}, which are no monosaccharides or substituents with a glycowork mass ({sorted(_VALID_COMPONENTS)}).")
    if as_string and string_format != 'shorthand':
        if (names := _COMP_ENGINE_NAMES.get(string_format)) is None:
            raise ValueError(f"string_format has to be 'shorthand', {', '.join(map(repr, _COMP_ENGINE_NAMES))}, not {string_format!r}.")
        if unknown := [k for k in comp_dict if k not in names]:
            raise ValueError(f"{comp!r} contains {unknown}, which the {string_format} format has no name for.")
        parts = [(names[k], comp_dict[k]) for k in names if k in comp_dict]
        return ''.join(f"{n}({v})" for n, v in parts) if string_format == 'byonic' else '{' + '; '.join(f"{n}:{v}" for n, v in parts) + '}'
    if as_string:
        return ''.join(f"{f'({k})' if re.fullmatch(r'[+-](?:[A-Z][a-z]?[0-9]*)+', k) else _NAME_TO_CODE.get(k, k)}{v}" for k, v in sorted(comp_dict.items(), key = lambda x: (_COMP_ORDER.get(x[0], len(_COMP_ORDER)), x[0])))
    return comp_dict


def IUPAC_to_SMILES(glycan_list: str | list[str] # List of IUPAC-condensed glycans or single glycan
                    ) -> list[str]: # List of corresponding SMILES strings; empty for anything without a defined structure
    "Convert list of IUPAC-condensed glycans to isomeric SMILES"
    from glycowork.motif.smiles import glycan_to_smiles, GlycanSMILESError
    if not (isinstance(glycan_list, (list, tuple)) or ('pandas' in sys.modules and isinstance(glycan_list, (pd.Series, pd.Index))) or ('numpy' in sys.modules and isinstance(glycan_list, np.ndarray))):  # only a loaded pandas or numpy can have made a Series or an array, and checking for one would load it
        glycan_list = [glycan_list]
    res = []
    for g in glycan_list:
        try:
            res.append(glycan_to_smiles(g))
        except GlycanSMILESError:
            try:
                res.append(glycan_to_smiles(canonicalize_iupac(g)))
            except (GlycanSMILESError, ValueError):  # canonicalize_iupac raises on compositions, which have no defined structure either
                res.append('')
    return res


iupac_to_smiles = IUPAC_to_SMILES


_CSDB_ULOSONIC = ('Neu', 'Kdn', 'Kdo', 'Ko', 'Pse', 'Leg', '4eLeg', '8eLeg', 'Aci', '8eAci', 'Dha')  # carboxyl carbon 1
_CSDB_KETOSES = _CSDB_ULOSONIC + ('Fru', 'Psi', 'Sor', 'Tag', 'Sed', 'Xul', 'Rul')  # anomeric carbon 2
_CSDB_IMPLIED_N = {'Neu': (5,), 'Pse': (5, 7), 'Leg': (5, 7), '4eLeg': (5, 7), '8eLeg': (5, 7), 'Aci': (5, 7), '8eAci': (5, 7), 'Mur': (2,)}  # base names that carry their amino groups, so CSDB writes only their acyls (Ac(1-5)aXNeup)
_CSDB_X = _CSDB_ULOSONIC + ('Abe', 'Tyv', 'Par', 'Asc', 'Col')  # names that fix their own configuration, which CSDB marks X (aXKdop, aXColp)
_CSDB_SUPERCLASS = ('Hex', 'dHex', 'Pen', 'Hep', 'Oct', 'Non')  # no known configuration or ring size
_CSDB_GENERIC = r'(?:\d(?:,\d)*d)?(?:[DL]{2})?[A-Z][a-z]{2}(?:Hex|Hep|Oct|Non)'  # 6dAraHex, 4dThrHex, LDManHep, which CSDB writes with a lower-case configurational prefix (6daraHex, LDmanHep)
_CSDB_GROUP = r'(?:PP?)?(?:EtN|GroA|GroN|Cho|Gro|Me)(?![a-z])|[A-Z][a-z]+|PP|P|S'
_CSDB_CHIRAL = ('Ala', 'Ser', 'Thr', 'Lys', 'Asp', 'Glu', 'Hse', 'Gro', 'Pyr')  # substituents with anomer x and a configuration, which glycowork does not hold (x?Ala)
_CSDB_ACHIRAL = ('EtN', 'Cho', 'Gly', 'Etg', 'Mal')  # xXEtN
_CSDB_NONSUGAR = re.compile(rf"x[DLXRS?](?:{'|'.join(_CSDB_ACHIRAL + tuple(c for c in _CSDB_CHIRAL if c != 'Gro') + ('Lac', 'GroA', 'GroN'))})\??|l[DLXRS?]GroA")  # substituents, never a sugar, also with the ? of an unknown ring size (xLAla?); CSDB files glyceric acid with its lipids (lDGroA)
_CSDB_LINEAR = re.compile(r'(?:^|[\[\],)>])[abx?][DLX?][\dA-Za-z,-]*(?:\((?:\d|\?)[NCS]?-|$)')  # a CSDB residue (aDGlcp, xXEtN, xD2,5anhMan-ol) before its linkage or at the reducing end, also after an alternative (<<...>>?DManp)


@lru_cache(maxsize = 1)
def _csdb_stems() -> tuple[MappingProxyType, re.Pattern, re.Pattern]: # Default configuration per name (read-only, as it is cached), glycowork residue pattern, CSDB residue pattern
    "Residue names CSDB Linear shares with glycowork, from smiles.ENANTIOMER, which smiles.py builds on this module"
    from glycowork.motif.smiles import ENANTIOMER
    stems = ENANTIOMER | {k[:-1]: v for k, v in ENANTIOMER.items() if k.endswith('f') and k[:-1] not in ENANTIOMER} | dict.fromkeys(_CSDB_SUPERCLASS + ('Gro',), '?') | {'8eLeg': 'D', '8eAci': 'L', 'Ery': 'D', 'Thre': 'D', 'Ace': 'L', 'Rul': 'D', 'Xul': 'D'}
    names = '|'.join(sorted((k for k in stems if not (k.endswith('f') and k[:-1] in stems)), key = len, reverse = True))
    return (MappingProxyType(stems), re.compile(rf'(?:(\d,\d)-Anhydro-)?(?:([DL])-)?({names}|{_CSDB_GENERIC})(f?)(.*?)(-ol|-onic|-aric)?'),
            re.compile(rf'([abx?l])([DLXRS?])(?:(\d,\d)anh)?({names}|(?:\d(?:,\d)*d)?(?:[DL]{{2}})?[a-z]{{3}}(?:Hex|Hep|Oct|Non))([pfa?]?)((?:\d+en)*)((?:\d*N)*)(A?)((?:\d+(?:F|Cl|Br|I))*)(-ol|-onic|-aric)?'))


def _csdb_carboxyl(stem: str, # Residue name without configuration
                   uronic: bool, # Whether it is a uronic acid
                   suffix: str | None # -ol, -onic, or -aric
                   ) -> int | None: # Carbon of the carboxyl group, whose N is an amide
    "Carboxyl carbon of an acidic residue: C1 of ulosonic and aldonic acids, the last carbon of a uronic acid"
    if suffix in ('-onic', '-aric') or stem in _CSDB_ULOSONIC:
        return 1
    return (5 if stem in ('Rib', 'Ara', 'Xyl', 'Lyx', 'Pen') else 7 if 'Hep' in stem else 6) if uronic else None


def _csdb_residue(label: str, # glycowork residue name, such as GlcNAc6S
                  glycan: str # Glycan it is part of, for error messages
                  ) -> tuple[str, list[tuple[str, str]], bool, str, int | None]: # CSDB residue name without anomer (DGlcpN), substituents as (position, group), whether it is open-chain, stem, carboxyl carbon
    "Splits a glycowork residue into the CSDB Linear residue name and the substituents CSDB writes as residues of their own"
    stems, pattern, _ = _csdb_stems()
    if not (m := pattern.fullmatch(label)):
        raise ValueError(f"'{label}' in '{glycan}' is not a residue CSDB Linear can write.")
    anh, dl, stem, ring, rest, suffix = m.groups()
    amines, implied = {2, 4} if stem == 'Bac' else set(), _CSDB_IMPLIED_N.get(stem, ())
    stem = 'Qui' if stem == 'Bac' else stem  # bacillosamine is 2,4-diamino-2,4,6-trideoxy-D-glucose, which CSDB writes as DQuipN4N
    uronic, subs, en, halo = False, [], [], []
    while rest:
        done = label[:m.end(5) - len(rest)]  # the name without -ol, -onic, or -aric
        if t := re.match(r'(\d)en', rest):
            en.append(t.group(1))
        elif t := re.match(r'A(?![a-z])', rest):
            uronic = True
        elif t := re.match(rf'(\d+)?N(?!H)({_CSDB_GROUP})?', rest):
            if t.group(1) is None and (2 in amines and not (uronic and not t.group(2)) or done.endswith(('P', 'S')) or len(implied) > 1):  # GlcNAcN, QuiNAcNBut, KdoOPN and PseNAc do not say which amino group they mean
                raise ValueError(f"'{label}' in '{glycan}' does not say where its amino groups sit.")
            carboxyl = _csdb_carboxyl(stem, uronic, suffix)
            pos = int(t.group(1)) if t.group(1) else carboxyl if uronic and not t.group(2) else implied[0] if implied else 2
            if pos == carboxyl and not t.group(2):  # GalAN, GalA6N, Neu1N5Ac: the amide of the carboxyl group
                subs.append((str(pos), 'NH2'))
                rest = rest[t.end():]
                continue
            if pos in amines:  # ManNAc2NAc names its 2-amino group twice
                raise ValueError(f"'{label}' in '{glycan}' does not say where its amino groups sit.")
            amines |= set() if pos in implied else {pos}
            subs += [(str(pos), t.group(2))] if t.group(2) else []
        elif t := re.match(r'\d+(?:F|Cl|Br|I)(?![a-z])', rest):  # a deoxyhalogeno sugar, which CSDB writes in the residue name (6F)
            halo.append(t.group())
        elif uronic and done.endswith('A') and (t := re.match(rf'()({_CSDB_GROUP})', rest)):  # GalAAla, the amino acid amide of a uronic acid
            subs.append((str(_csdb_carboxyl(stem, uronic, suffix)), t.group(2)))
        elif t := re.match(rf'(\d+|O)(?!PGroAN(?![a-z]))({_CSDB_GROUP})', rest):  # the N of a glyceramide phosphate (GalNAc3PGroAN) is no amino group of the sugar
            subs.append(('?' if t.group(1) == 'O' else t.group(1), t.group(2)))
        else:
            raise ValueError(f"'{label}' in '{glycan}' has modifications ('{rest}') CSDB Linear cannot write.")
        rest = rest[t.end():]
    config = 'X' if stem in _CSDB_X or re.match(r'[DL]{2}', stem) else dl or stems.get(stem + ring, stems.get(stem))
    if config is None:
        raise ValueError(f"'{label}' in '{glycan}' does not state the absolute configuration CSDB Linear needs.")
    open_chain = bool(suffix) or stem in ('Gro', 'Ery', 'Thre')
    name = re.sub(r'[A-Z][a-z]{2}(?=Hex|Hep|Oct|Non)', lambda x: x.group().lower(), stem) if re.fullmatch(_CSDB_GENERIC, stem) else stem
    ring = '' if open_chain else ring or ('' if stem in _CSDB_SUPERCLASS else 'p')
    amine = ''.join('N' if p == 2 else f'{p}N' for p in sorted(amines, key = lambda p: (p != 2, p)))
    return f"{config}{anh + 'anh' if anh else ''}{name}{ring}{''.join(e + 'en' for e in en)}{amine}{'A' if uronic else ''}{''.join(halo)}{suffix or ''}", subs, open_chain, stem, _csdb_carboxyl(stem, uronic, suffix)


def _csdb_substituent(group: str # glycowork substituent, such as Ac, PEtN, or Lac
                      ) -> tuple[str, str, str]: # CSDB residue name ('' for a bare phosphate or sulfate), phosphate bridge (P-, P-P-), donor carbon
    "A glycowork substituent as the CSDB residue that carries it"
    if group in ('P', 'S', 'PP'):
        return '', '-'.join(group) + '-', ''
    bridge, group = re.fullmatch(r'(PP|P)?(?=[A-Z])(.*)', group).groups()
    name = f"x?{group}" if group in _CSDB_CHIRAL else f"xX{group}" if group in _CSDB_ACHIRAL else {'Lac': 'xRLac', 'Hb': 'l?3HOBut', 'GroA': 'l?GroA', 'GroN': 'x?GroN'}.get(group, group)  # glycowork's Lac is the (R)-lactyl ether, its Hb the 3-hydroxybutyryl CSDB files as a lipid (lR3HOBut), as it does glyceric acid (lDGroA)
    return name, '-'.join(bridge) + '-' if bridge else '', '2' if group in ('Lac', 'Pyr') and not bridge or group == 'GroA' and bridge else '1'  # the phosphate of PGroA sits on O-2 of glyceric acid, lDGroA(2-P-6)


def glycan_to_csdb(glycan: str # Glycan in IUPAC-condensed format
                   ) -> str: # Glycan in CSDB Linear, e.g., bDGalp(1-4)[Ac(1-2)]?DGlcpN
    "Convert glycan from IUPAC-condensed to CSDB Linear, the notation of the Carbohydrate Structure Database (csdb.glycoscience.ru)"
    from glycowork.motif.graph import _glycan_graph
    if '{' in glycan or glycan.startswith('['):
        raise ValueError(f"'{glycan}' has floating parts or is a repeating unit, which CSDB Linear cannot write.")
    graph = _glycan_graph(glycan)
    labels = {n: d['string_labels'] for n, d in graph.nodes.items()}

    def rank(acceptor: str) -> int:
        return 99 if acceptor.startswith('?') else int(re.match(r'\d+', acceptor).group())

    def subtree(node: int, anomer: str, donor: str | None) -> tuple[str, str, str]:
        "CSDB text of a residue with everything attached to it: (text before the residue, the residue with its anomer, phosphate bridge it links through)"
        token, subs, open_chain, stem, carboxyl = _csdb_residue(labels[node], glycan)
        token = ('x' if open_chain else anomer or '?') + token
        own_bridge = ''
        if donor is not None and (b := next((s for s in subs if s[0] == donor and s[1] in ('P', 'PP')), None)):  # GlcNAc1P(a1-6)Man is the phosphodiester (1-P-6)
            subs.remove(b)
            own_bridge = '-'.join(b[1]) + '-'
        kids = []  # (sugar or not, acceptor position, text, name that breaks ties)
        for linkage in graph.succ[node]:
            if not (link := re.fullmatch(r'([ab?]?)([\d?])-([\d?]+(?:/[\d?]+)*)', labels[linkage])):
                raise ValueError(f"'{labels[linkage]}' in '{glycan}' is not a linkage CSDB Linear can write.")
            child_anomer, d, acceptors = link.groups()
            bridge = ''
            if acceptors.isdigit() and (b := next((s for s in subs if s[0] == acceptors and s[1] in ('P', 'PP')), None)):  # GlcNAc(b1-6)Man6P, the same phosphodiester written on its acceptor
                subs.remove(b)
                bridge = '-'.join(b[1]) + '-'
            before, child, child_bridge = subtree(graph.succ[linkage][0], child_anomer, d)
            alts = acceptors.split('/')
            text = f"<<{'|'.join(f'{child}({d}-{bridge or child_bridge}{a})' for a in alts)}>>" if len(alts) > 1 else f"{child}({d}-{bridge or child_bridge}{acceptors})"  # <<A(1-3)|A(1-4)>>
            kids.append((0, alts[0], before + text, child))
        if len(pyr := sorted((p for p, g in subs if g == 'Pyr' and p != '?'), key = int, reverse = True)) == 2:  # a pyruvate ketal bridges two positions, (2-6:2-4) with the higher first
            subs = [s for s in subs if s[1] != 'Pyr']
            kids.append((1, pyr[0], f"x?Pyr(2-{pyr[0]}:2-{pyr[1]})", 'x?Pyr'))  # bivalent, so ahead of a substituent but behind a sugar chain, as CSDB writes it
        c1 = '2' if stem in _CSDB_KETOSES else '1'
        aglycone = ''
        if donor is None and (ag := next((s for s in subs if s[0] == c1 and s[1] != 'NH2' and not open_chain or open_chain and s[1] in ('P', 'PP')), None)):  # Glc1Cer, Manf1Me, GlcN1P, Rib5P-ol: what the reducing end is linked to, which CSDB writes last
            subs.remove(ag)
            name, bridge, _ = _csdb_substituent(ag[1])
            aglycone = f"({ag[0]}-{bridge}{'1' if ag[1] in ('Cer', 'Me') else '2' if ag[1] == 'GroA' else '3' if ag[1] == 'PGroA' else '?'}){'CER' if name == 'Cer' else name}" if name else f"({ag[0]}-{bridge[:-1]}"  # Glc1GroA is the glycoside of O-2 of glyceric acid, Glc1PGroA its 3-phosphate
        for p, g in subs:
            name, bridge, d = _csdb_substituent(g)
            d = '2' if p == str(carboxyl) and g in _CSDB_CHIRAL[:7] + ('Gly', 'GroN') else d  # an amino acid or serinol amide of the carboxyl group links through its 2-amino group, xLThr(2-6), x?GroN(2-6)
            kids.append((2, p, f"{name}({d}-{bridge}{p})" if name else f"{bridge}{p})", name or bridge))
        main = min(kids, key = lambda k: (k[0], rank(k[1]), k[3])) if kids else None  # a sugar chain before a pyruvate before a substituent, then the lower position (CSDB's rules)
        side = sorted((k for k in kids if k is not main), key = lambda k: (-rank(k[1]), k[3]))  # side chains share one bracket, the higher position first
        return (main[2] if main else '') + (f"[{','.join(k[2] for k in side)}]" if side else ''), token + aglycone, own_bridge

    before, token, _ = subtree(max(graph.nodes), '?', None)
    return before + token


def _csdb_tree(csdb: str # Glycan in CSDB Linear
               ) -> list[list]: # Residues as [name, parent index, linkage text, bracket depth], in written order, so the reducing end is last
    "Parses CSDB Linear into a tree, merging alternative positions of one residue (<<A(1-3)|A(1-4)>>) into A(1-3/4)"
    csdb = re.sub(r'(?<!\d)\d*%|(?<=Gro)\?(?=[AN]\()', '', re.sub(r'\s*//.*$', '', csdb.strip()))  # comments, the amounts of non-stoichiometric residues (40%Ac, %P), which glycowork writes as present, and the unknown ring size of glyceric acid and serinol (lDGro?A, x?Gro?N)

    def merge(m: re.Match) -> str:
        alts = [re.fullmatch(r'(.+?)\(([\d?]+)-((?:[PS]-)*)([\d?]+)\)', a) for a in m.group(1).split('|')]
        if not all(alts) or len({a.group(1, 2, 3) for a in alts}) > 1:
            raise ValueError(f"'{m.group()}' are alternatives that glycowork cannot hold in one residue.")
        return f"{alts[0].group(1)}({alts[0].group(2)}-{alts[0].group(3)}{'/'.join(sorted((a.group(4) for a in alts), key = lambda p: (not p.isdigit(), int(p) if p.isdigit() else 0)))})"

    csdb = re.sub(r'<<?([^<>]+)>>?', merge, csdb)
    nodes, levels, pos = [], [([], [])], 0  # per bracket: its finished side chains, and the chain waiting for its next residue
    for m in re.finditer(r'\[|\]|,(?!\d)|((?:[SP]-)*[SP])-([\d?]+)\)|((?:[\w?-]|(?<=\d),(?=\d))+)(?:\(([^()]*)(?:\)|$))?', csdb):  # a residue (with the comma of 2,5anh) and its linkage, or a bare phosphate or sulfate (P-4)); a repeating unit (/n=?/, -4)...(1-) stops the reading
        if m.start() != pos:
            break
        pos = m.end()
        if m.group() == '[':
            levels.append(([], []))
        elif m.group() == ']':
            if len(levels) < 2:
                break
            done, waiting = levels.pop()
            levels[-1][1].extend(done + waiting)
        elif m.group() == ',':
            levels[-1][0].extend(levels[-1][1])
            levels[-1][1].clear()
        else:
            nodes.append(([m.group(1).replace('-', ''), None, f"-{m.group(2)}"] if m.group(1) else [m.group(3), None, m.group(4)]) + [len(levels) - 1])
            for k in levels[-1][1]:
                nodes[k][1] = len(nodes) - 1
            levels[-1][1][:] = [len(nodes) - 1] if nodes[-1][2] is not None else []
    if pos != len(csdb) or len(levels) != 1 or levels[0][0] or not nodes or nodes[-1][2] and not re.fullmatch(r'[\d?]+-(?:[PS]-)*[PS]', nodes[-1][2]):
        raise ValueError(f"'{csdb}' is not a CSDB Linear oligosaccharide glycowork can read.")
    return nodes


def _csdb_label(token: str, # CSDB residue, such as aDGlcpN
                subs: list[tuple[str, str]], # Its substituents as (position, glycowork group)
                ) -> tuple[str, str]: # glycowork residue name, anomer
    "glycowork name of a CSDB residue with its substituents, in the spelling lib has for it"
    stems, _, pattern = _csdb_stems()
    an, cfg, anh, stem, ring, en, amines, uronic, halo, suffix = pattern.fullmatch(token).groups()
    stem = re.sub(r'[a-z]{3}(?=Hex|Hep|Oct|Non)', lambda x: x.group().capitalize(), stem)
    amines = [2 if a == 'N' else int(a[:-1]) for a in re.findall(r'\d*N', amines)]
    default = stems.get(stem + ('f' if ring == 'f' else ''), stems.get(stem))
    head = f"{anh + '-Anhydro-' if anh else ''}{cfg + '-' if cfg in 'DL' and cfg != default and stem not in _CSDB_X and not re.match('[DL]{2}', stem) else ''}{stem}{'f' if ring == 'f' else ''}"
    carboxyl = _csdb_carboxyl(stem, bool(uronic), suffix)
    by_pos = {}
    for p, g in subs:
        by_pos.setdefault(p, []).append(g)
    acyls = by_pos.pop('2', []) if 2 in amines or stem == 'Mur' else None  # what the 2-amino group carries; glycowork writes muramic acid's (MurNAc)
    acyl2 = None if acyls is None else ''.join(acyls)
    amide = 'NH2' in by_pos.get(str(carboxyl), [])
    numbered = [(int(e), f"{e}en") for e in re.findall(r'\d+', en)] + [(int(re.match(r'\d+', h).group()), h) for h in re.findall(r'\d+[A-Z][a-z]?', halo)]
    numbered += [(p, f"{p}N" + ''.join(by_pos.pop(str(p), []))) for p in amines if p != 2]
    numbered = [t for _, t in sorted(numbered + [(99 if p == '?' else int(p.split('/')[0]), f"{'O' if p == '?' else p}{g}") for p, gs in by_pos.items() for g in gs if not (g == 'NH2' and p == str(carboxyl))])]
    acid = 'A' if uronic else ''
    if acyl2 is None:
        leads = [(acid, [])]  # (start of the name, numbered parts it adds), the default spelling first
    else:
        n = '' if stem == 'Mur' and not acyl2 else 'N'
        short, positional = (f"{n}{acyl2}{acid}", []), (f"{n}{acid}", [f"2{acyl2}"])
        leads = [positional, short] if acyl2 == 'S' or (head + ''.join(positional[0]) + positional[1][0] in lib) > (head + short[0] in lib) or acyl2 not in ('', 'Ac', 'Gc', 'Ala', 'But', 'Fo', 'Me', 'Am') and head + short[0] not in lib else [short, positional]  # GlcNAc and GalNAla, but GlcN2S and GlcN2Myr, as lib writes most of them
        leads += [(acid, [f"2N{acyl2}"])] if uronic else []  # ManA2NAc3NAc, GalA2N
        leads += [(f"N{a}{acid}", [f"2{b}"]) for a, b in permutations(acyls)] + [(f"N{acid}", [f"2{a}" for a in acyls])] if len(acyls) == 2 else []  # N-acyl-N-methyl: GlcNMeOCm2Vac, GlcN2Me2Ole3Cm
    if amide:  # a uronamide: GalA6N, GalNAcAN, or GalNAcAOAcN
        leads = [(b, ln + [f"{carboxyl}N"]) for b, ln in leads] + [(b + 'N', ln) for b, ln in leads if b.endswith('A')] + [(b, ln + ['N']) for b, ln in leads if b.endswith('A')]
    name = head + leads[0][0] + ''.join(sorted(leads[0][1] + numbered, key = lambda t: (not t[0].isdigit(), int(re.match(r'\d*', t).group() or 0)))) + (suffix or '')
    if name in lib or len(numbered) > 6:
        return name, an
    bac = [(re.sub(r'^N(?:Ac|Gc)?', '', b), [f"2{acyl2}"] * bool(acyl2) + [t if t != '4N' else '' for t in (re.sub(r'^4N(?=[A-Z])', '4', t) for t in numbered)]) for b, ln in leads if b.startswith('N') and not ln] if stem == 'Qui' and {2, 4} <= set(amines) else []  # bacillosamine, Bac2Ac4Ac
    for i, (b, ln) in enumerate(leads + bac):  # lib has one spelling of most residues, not always the default one (GalOMeNAla, FucOSOMe, ManA2NAc3NAc, Bac2Ac4Ac)
        h, items = (head.replace('Qui', 'Bac'), [b] * bool(b) + [t for t in ln if t]) if i >= len(leads) else (head, [b] * bool(b) + ln + numbered)
        if acid and b.endswith('A') and (c := next((t for t in items if re.fullmatch(rf'{carboxyl}[A-Z][a-z]+[AN]?', t)), None)):  # GalAAla, an amino acid amide written without its position
            items = [b + c[len(str(carboxyl)):]] + [t for t in items if t not in (b, c)]
            b = items[0]
        for perm in permutations(items):
            if ('N' not in perm or b not in perm or perm.index('N') >= perm.index(b)) and (cand := h + ''.join(perm) + (suffix or '')) in lib:  # a bare N is the uronamide only after the A, or the amine itself
                return cand, an
    return name, an


def csdb_to_iupac(csdb: str # Glycan in CSDB Linear
                  ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from CSDB Linear (Carbohydrate Structure Database), such as bDGalp(1-4)[Ac(1-2)]bDGlcpN, to barebones IUPAC-condensed format; a repeating unit, -3)aDGlcp(1-4)bDGalp(1-, ends in a copy of its first residue, Glc(a1-4)Gal(b1-3)Glc"
    repeat = re.fullmatch(r'-((?:P-)*)([\d?]+)\)(.+)\(([\d?]+)-((?:P-)*)', re.sub(r'\s*//.*$', '', csdb.strip()))  # the phosphate of a phosphodiester between units is written at either end, -P-3)...(1- or -3)...(1-P-
    nodes = _csdb_tree(repeat.group(3) + (f"({repeat.group(4)}-{bridge[:-1]}" if (bridge := repeat.group(1) + repeat.group(5)) else '') if repeat else csdb)
    first = next(i for i, n in enumerate(nodes) if not n[3]) if repeat else None  # the residue the next unit is linked to, after the side chains CSDB writes ahead of it
    kids = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        if n[1] is not None:
            kids[n[1]].append(i)
    sugar = [bool(_csdb_stems()[2].fullmatch(n[0])) and not _CSDB_NONSUGAR.fullmatch(n[0]) and not (re.fullmatch(r'x[DLXRS?]Gro', n[0]) and (not kids[i] and i != first or n[1] is None and not repeat)) for i, n in enumerate(nodes)]  # a glycerol leaf or reducing end is a substituent (GalOPGro, Gal1Gro), a glycerol within a chain, also that of repeating units, a residue
    if unknown := [n[0] for i, n in enumerate(nodes) if (not sugar[i] and re.match(r'[abx?][DLXRS?][A-Z\d]', n[0]) and not _CSDB_NONSUGAR.fullmatch(n[0]) and not re.fullmatch(r'x[DLXRS?]Gro', n[0])) or (sugar[i] and _csdb_stems()[2].fullmatch(n[0]).group(5) == 'a') or n[0].startswith('Subst')]:  # CSDB residues glycowork has no name for (xL4dEry-ol, x?Gro-al), open-chain forms (xDGalaN), and aliases (Subst)
        raise ValueError(f"'{csdb}' has residues glycowork cannot hold: {unknown}.")
    if any(kids[i] or not re.fullmatch(r'[1?]-[\d?/]+|[2?]-P-[\d?/]+', n[2] or '') if n[1] is not None else not all(re.fullmatch(r'[\d?]+-(?:[2?]|P-[3?])', nodes[k][2] or '') for k in kids[i]) for i, n in enumerate(nodes) if re.fullmatch(r'[xl][DLXRS?]GroA', n[0])):  # glycowork's GroA is the ester or amide of glyceric acid and its PGroA the 2-phosphate; at the reducing end they are the glycoside of O-2 and the 3-phosphate
        raise ValueError(f"'{csdb}' links glyceric acid through positions glycowork has no name for.")

    def link(i: int) -> tuple[str, str, str]:
        "Donor carbon, phosphate or sulfate bridge, and acceptor position of a residue's linkage to its parent"
        if m := re.fullmatch(r'-([\d?/]+)', text := nodes[i][2] or ''):  # P-4), S-6)
            return '', '', m.group(1)
        if not (m := re.fullmatch(r'([\d?]+)[NCS]?-((?:[PS]-)*)([\d?/]+(?::[\d?]+-[\d?]+)*)', text) or re.fullmatch(r'([\d?]+)-((?:[PS]-?)+)()', text + '-')):
            raise ValueError(f"'{text}' in '{csdb}' is not a CSDB linkage glycowork can read.")
        return m.group(1), m.group(2).replace('-', ''), m.group(3)

    def group(i: int) -> str:
        "glycowork name of a substituent with whatever it carries (Ac(1-2)xLAla(1-4) to AlaAc)"
        return re.sub(r'^[xl?][DLXRS?](?=a?[A-Z\d])', '', nodes[i][0]).rstrip('?').replace('3HOBut', 'Hb') + ''.join(group(k) for k in kids[i])  # lXGc?, xDAla? carry an unknown ring size; xDaThr is allo-threonine

    def write(i: int, extra: list[tuple[str, str]]) -> tuple[str, str]:
        subs, parts = list(extra), []
        for k in kids[i]:
            d, bridge, acc = link(k)
            if sugar[k]:
                text, anomer = write(k, [(d, bridge)] if bridge else [])  # (1-P-6) is a phosphodiester, which glycowork writes on the donor, GlcNAc1P(a1-6)Man
                parts.append(f"{text}({anomer if anomer in 'ab?' else ''}{d}-{acc})")
            elif ':' in acc:  # x?Pyr(2-6:2-4) bridges two positions
                subs += [(a, group(k)) for a in re.findall(r'(?:^|:[\d?]+-)([\d?]+)', acc)]
            else:
                subs.append((acc, ('' if group(k) in ('P', 'S') else bridge) + group(k)))
        names[i], anomer = _csdb_label(nodes[i][0], subs)
        return ''.join(parts[:i != first]) + ''.join(f'[{p}]' for p in parts[i != first:]) + names[i], anomer  # the side chains of a repeating unit's first residue stay in brackets, [Glc(b1-3)]GlcA(a1-3)Man(a1-2)GlcA

    root, extra, names = len(nodes) - 1, [], {}
    if repeat and not (sugar[root] and sugar[first]) or any(sugar[k] for i in range(root) if not sugar[i] for k in kids[i]):  # Glc on the serine of GalA6Ser, or GlcA(1-3)Ac(1-2)GalN with its acetyl written into the chain
        raise ValueError(f"'{csdb}' has a sugar on a substituent or a repeating unit that ends in one, which glycowork cannot read.")
    if nodes[root][0] in ('Und', 'Dol') and len(kids[root]) == 1 and sugar[kids[root][0]]:  # a lipid carrier, which glycowork leaves out as the KCF reader does, keeping its pyrophosphate (GlcNAc1PP)
        d, bridge, _ = link(kids[root][0])
        extra, root = [(d, bridge)] if bridge else [], kids[root][0]
    elif not sugar[root]:  # an aglycone: Cer, Me, xLSer
        if len(kids[root]) != 1 or not sugar[kids[root][0]]:
            raise ValueError(f"'{csdb}' has a reducing end glycowork cannot read.")
        d, bridge, _ = link(kids[root][0])
        extra, root = [(d, bridge + {'CER': 'Cer'}.get(name := re.sub(r'^[xl?][DLXRS?](?=[A-Z])', '', nodes[root][0]), name))], kids[root][0]
    elif nodes[root][2]:  # aDGlcpN(1-P, a reducing-end phosphate
        d, bridge, _ = link(root)
        extra = [(d, bridge)]
    text, anomer = write(root, extra)
    return f"{text}({anomer if anomer in 'ab?' else ''}{repeat.group(4)}-{repeat.group(2)}){names[first]}" if repeat else text


def linearcode_to_iupac(linearcode: str # Glycan in LinearCode format
                        ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from LinearCode, such as Ab4(Fa3)GNb2Ma3(Ma6)Mb4GNb4GN;N, to barebones IUPAC-condensed format"
    body, sep, aglycone = re.fullmatch(r'([^;:#]*)([;:#]?)(.*)', linearcode.strip()).groups()  # a peptide or protein after ; (N, S/T, Asn) is the carrier and is dropped; a ceramide after # or : stays
    parts, out = re.split(r',(?![^\[]*\])', body), []  # the core, then the floating parts of unknown attachment (,NNa?,F)
    for i, part in enumerate(parts):
        tokens, end, depth = [], 0, 0
        for t in _LINEARCODE_TOKEN.finditer(part):
            if t.start() != end:
                break
            tokens.append(t)
            end, depth = t.end(), depth + {'(': 1, ')': -1}.get(t.group(), 0)
            if depth < 0:
                break
        if end != len(part) or depth or not tokens or not tokens[-1].group('code'):
            raise ValueError(f"'{linearcode}' is not LinearCode glycowork can read; repeats ({{n...}}), anchored fragments (%), and alternative units (//) are not supported.")
        text = ''
        for j, t in enumerate(tokens):
            if not t.group('code'):
                text += '[' if t.group() == '(' else ']'
                continue
            root = j == len(tokens) - 1
            code, sigil, mods, anomer, pos = t.group('code', 'sigil', 'mods', 'anomer', 'pos')
            stem, uronic, native, cfg, ring = _LINEARCODE['NJ' if code == 'NG' else code]  # NG is Neu5Gc in the LiCoRR extension
            if sigil in ("'", '~') and cfg in ('X', '?'):
                raise ValueError(f"'{t.group()}' in '{linearcode}' has no other configuration.")
            if sigil in ("'", '~'):
                cfg = 'L' if cfg == 'D' else 'D'
            ring = ('f' if ring == 'p' else 'p') if sigil in ('^', '~') else ring
            if anomer == 'o' and not (root and i == 0):
                raise ValueError(f"'{t.group()}' in '{linearcode}' is open-chain, which only the reducing end can be.")
            amines, subs = {native[0]} if native and native[0] == 2 else set(), [(str(native[0]), native[1])] if native else []
            done = 0
            for m in re.finditer(r'([\d?]+(?:,[\d?]+)*)?(PYR|PC|PE|EP|ME|NS|S|P|T|N|Q),?', mods or ''):  # [6S], [2P,6S], [4,6PYR], also GlycanFormatConverter's [3S6S]
                if m.start() != done:
                    break
                done = m.end()
                for p in (m.group(1) or '?').split(','):
                    if m.group(2) in ('N', 'Q', 'NS'):  # an amino group: acetylated, free, or N-sulfated
                        if not p.isdigit():
                            raise ValueError(f"'{t.group()}' in '{linearcode}' does not say where its amino group sits.")
                        amines.add(int(p))
                        subs += [(p, 'Ac')] if m.group(2) == 'N' else [(p, 'S')] if m.group(2) == 'NS' else []
                    else:
                        subs.append((p, _LINEARCODE_GROUPS[m.group(2)]))
            if done != len(mods or ''):
                raise ValueError(f"'{t.group()}' in '{linearcode}' has modifications glycowork cannot read.")
            carbon = '2' if stem in _CSDB_KETOSES else '1'
            if root and i == 0 and sep in ('#', ':') and aglycone in ('Cer', 'C'):
                subs.append((carbon, 'Cer'))
            open_chain = root and i == 0 and anomer == 'o'
            amine = ''.join('N' if p == 2 else f'{p}N' for p in sorted(amines, key = lambda p: (p != 2, p)))
            name = _csdb_label(f"?{cfg}{stem}{'' if open_chain else ring}{amine}{uronic}{'-ol' if open_chain else ''}", subs)[0]
            if root and i == 0 and not pos:  # glycowork holds no anomer at the reducing end
                text += name
            elif anomer or pos or root:
                text += f"{name}({(anomer or '?').replace('x', '?')}{carbon}-{pos or '?'})"
            else:
                raise ValueError(f"'{t.group()}' in '{linearcode}' has no linkage.")
        out.append(text)
    return ''.join(f'{{{f}}}' for f in out[1:]) + out[0]


def glycan_to_linearcode(glycan: str # Glycan in IUPAC-condensed format
                         ) -> str: # Glycan in LinearCode, e.g., Ab4(Fa3)GNb2Ma3(Ma6)Mb4GNb4GN;
    "Convert glycan from IUPAC-condensed to LinearCode, the notation of the CFG glycan database and GlycomeAtlas, with branches in the order of its rules (Banin et al. 2002): the more frequent residue, then the lower position continues the main chain"
    from glycowork.motif.graph import _glycan_graph
    if glycan.startswith('[') or '^' in glycan or '|' in glycan:
        raise ValueError(f"'{glycan}' is a repeating unit or has anchored floating parts, which LinearCode cannot write.")
    _, _, pattern = _csdb_stems()
    codes = {v[:3]: k for k, v in _LINEARCODE.items()}
    aglycones = {'Asn': ';N', 'Ser': ';S', 'Thr': ';T', 'Cer': '#Cer'}  # an amino acid by its one-letter code after ;, a ceramide after #, as GlycomeAtlas writes it
    end = [';']

    def residue(label: str, linked: set[str], root: bool) -> tuple[str, str, str]:
        "LinearCode residue without anomer, its code, and its anomeric carbon"
        try:
            name, subs, open_chain, stem, _ = _csdb_residue(label, glycan)
        except ValueError:
            raise ValueError(f"'{label}' in '{glycan}' is not a residue LinearCode can write.") from None
        _, cfg, anh, stem, ring, en, amines, uronic, halo, suffix = pattern.fullmatch('?' + name).groups()
        amines = {2 if a == 'N' else int(a[:-1]) for a in re.findall(r'\d*N', amines)}
        own = 5 if stem == 'Neu' else None
        acyl = [(int(p), g) for p, g in subs if p.isdigit() and int(p) in amines | {own}]
        subs, acyl_at = [s for s in subs if not (s[0].isdigit() and int(s[0]) in amines | {own})], dict(acyl)
        if len(acyl_at) < len(acyl) or anh or en or halo or suffix and not (root and suffix == '-ol'):  # N-acyl-N-methyl amines, anhydro, unsaturated, and halogeno sugars, and open chains other than the reduced end
            raise ValueError(f"'{label}' in '{glycan}' is not a residue LinearCode can write.")
        native = (own, acyl_at[own]) if own in acyl_at else (2, 'Ac') if 2 in amines and acyl_at.get(2) == 'Ac' and (stem, uronic, (2, 'Ac')) in codes else None
        if (code := codes.get((stem, uronic, native))) is None:
            raise ValueError(f"'{label}' in '{glycan}' is not a residue LinearCode can write.")
        mods, carbon = [], '2' if stem in _CSDB_KETOSES else '1'
        for a in sorted(amines - {native[0] if native else None}):
            if (m := {None: 'Q', 'Ac': 'N', 'S': 'NS'}.get(acyl_at.get(a))) is None:
                raise ValueError(f"'{label}' in '{glycan}' has an amino group LinearCode cannot write.")
            mods.append((a, f"{a}{m}"))
        groups = {v: k for k, v in _LINEARCODE_GROUPS.items()}
        for p, g in subs:
            if root and p == carbon and g in aglycones:
                end[0] = aglycones[g]
            elif g not in groups or p in linked or p == carbon and not root:  # a phosphate on a linked position or on the anomeric carbon is a phosphodiester (GlcNAc1P(a1-6)Man), which LinearCode cannot write
                raise ValueError(f"'{label}' in '{glycan}' has a substituent ('{p}{g}') LinearCode cannot write.")
            else:
                mods.append((99, groups[g]) if p == '?' else (int(p), f"{p}{groups[g]}"))  # an unknown position is left out, as in AbG[P]o
        default_cfg, default_ring = _LINEARCODE[code][3:]
        if default_cfg == '?' and cfg != '?':  # Z and ZN are a hexose and a HexNAc of unknown configuration
            raise ValueError(f"'{label}' in '{glycan}' is not a residue LinearCode can write.")
        flip_cfg, flip_ring = cfg not in ('X', default_cfg), not suffix and (ring or 'p') != default_ring
        sigil = '~' if flip_cfg and flip_ring else "'" if flip_cfg else '^' if flip_ring else ''
        mods = f"[{','.join(m for _, m in sorted(mods))}]" if mods else ''
        return f"{code}{sigil}{mods}{'o' if suffix else ''}", code, carbon

    def subtree(graph, node: int, root: bool) -> tuple[str, str, str, int]:
        "A residue with its children, the main chain on the left and the other branches in parentheses; its code, its anomeric carbon, and its size"
        kids = []
        for linkage in graph.succ[node]:
            if not (link := re.fullmatch(r'([ab?]?)([\d?])-([\d?]+(?:/[\d?]+)*)', graph.nodes[linkage]['string_labels'])) or not graph.succ[linkage]:
                raise ValueError(f"'{graph.nodes[linkage]['string_labels']}' in '{glycan}' is not a linkage LinearCode can write.")
            kids.append((*link.groups(), graph.succ[linkage][0]))
        token, code, carbon = residue(graph.nodes[node]['string_labels'], {acc for _, _, acc, _ in kids if acc.isdigit()}, root)
        written = []
        for anomer, d, acc, child in kids:
            text, child_code, child_carbon, size = subtree(graph, child, False)
            if d not in ('?', child_carbon):
                raise ValueError(f"'{graph.nodes[child]['string_labels']}' in '{glycan}' links from C{d}, not from its anomeric carbon, which LinearCode cannot write.")
            first = acc.split('/')[0]
            written.append(((list(_LINEARCODE).index(child_code), int(first) if first.isdigit() else -1, -size, text), f"{text}{anomer or '?'}{acc}", size))  # the more frequent residue, then the lower position (unknown lowest), then the longer chain continues the main chain
        written.sort()
        return (written[0][1] if written else '') + ''.join(f"({w[1]})" for w in written[1:]) + token, code, carbon, 1 + sum(w[2] for w in written)

    graph = _glycan_graph(re.sub(r'\{[^{}]*\}', '', glycan))
    core = subtree(graph, max(graph.nodes), True)[0]
    parts = []
    for bit in re.findall(r'\{([^{}]*)\}', glycan):  # floating parts, written after the core and a comma each, as GlycomeAtlas does (,NNa?)
        if not (m := re.fullmatch(r'(.*)\(([ab?]?)([\d?])-([\d?]+(?:/[\d?]+)*)\)', bit)):
            raise ValueError(f"'{{{bit}}}' in '{glycan}' is a floating part LinearCode cannot write.")
        part = _glycan_graph(m.group(1))
        text, code, carbon, size = subtree(part, max(part.nodes), False)
        if m.group(3) not in ('?', carbon):
            raise ValueError(f"'{{{bit}}}' in '{glycan}' links from C{m.group(3)}, not from its anomeric carbon, which LinearCode cannot write.")
        link = f"{m.group(2) or '?'}{m.group(4)}"
        parts.append(((list(_LINEARCODE).index(code), size, text), text + ('' if link == '??' else link)))
    return core + ''.join(',' + p for _, p in sorted(parts)) + end[0]


def glyseeker_to_iupac(linearcode: str # Glycan in Glyseeker format
                       ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from GlySeeker format to barebones IUPAC-condensed format"
    glycan = multireplace(linearcode[::-1], _GLYSEEKER_MAPPING)
    return '('.join(re.sub(r'([a-zA-Z])(\d)(\d)', r'\1\2-\3)', glycan).replace("Man(a1-4)GlcNAc", "Man(b1-4)GlcNAc").split('(')[:-1])


def iupac_extended_to_condensed(iupac_extended: str # Glycan in IUPAC-extended format
                                ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from IUPAC-extended to barebones IUPAC-condensed format"
    iupac_extended = re.sub(r'(?:^|(?<=[-\[]))((?:\d[a-z])?[a-z]*(?:[A-Z][a-z]{2}|Ko))p(?=[A-Z\d?-]|$)', r'\1', iupac_extended)  # the pyranose p right after the stem, also before substituents (MurpNAc, Digp3Me), but not the p ending a substituent (Gal6Aep, Neu5Pp, GlcNProp)
    iupac_extended = re.sub(r'\)-', ')', iupac_extended)   # Remove ')-' -> ')'
    # Find all occurrences of the pattern and apply the changes

    def replace_pattern(match):
        # Move the α or β after the next opening parenthesis, KEEP D-/L-
        return f"{match.group('dl') + '-' if match.group('dl') else ''}{match.group('after')}{match.group('alpha_beta') or match.group('greek')}"

    # Modified pattern to capture D-/L- separately
    pattern = re.compile(r"(?:(?P<alpha_beta>[αβßab\?])-(?P<dl>[DL])-|(?P<greek>[αβab?])-(?=[A-Z]))(?P<after>[^\)]*\()")  # the D-/L- may be omitted, as IUPAC does for α-Neup5Ac and GlyTouCan for ?-Kdop
    # Substitute the pattern in the string with our replace_pattern function
    adjusted_string = pattern.sub(replace_pattern, iupac_extended)
    # Handle reducing end sugar (no parentheses after)
    adjusted_string = re.sub(r'(?:[ab\?αβ]-([DL])-|[αβab?]-(?=[A-Z]))([A-Za-z]+)p?(.*)$',
                             lambda m: f"{m.group(1) + '-' if m.group(1) else ''}{m.group(2)}{m.group(3)}",
                             adjusted_string)
    adjusted_string = re.sub(r"-\(", "(", adjusted_string)
    adjusted_string = re.sub(r"\)-", ")", adjusted_string)
    adjusted_string = re.sub(r"\]-", "]", adjusted_string)
    if re.search(r'\([ab\?αβ]?\d+[→-]?$', adjusted_string):
        return adjusted_string[:adjusted_string.rindex('(')]
    return adjusted_string


def glycoct_to_iupac_int(glycoct: str, # GlycoCT format string
                         mono_replace: dict[str, str], # Monosaccharide replacement mappings
                         sub_replace: dict[str, str] # Substituent replacement mappings
                         ) -> tuple[dict[int, str], dict[int, list[tuple[str, int]]]]: # (Residue dict, IUPAC parts)
    "Internal function for GlycoCT conversion"
    # Dictionaries to hold the mapping of residues and linkages
    residue_dic, n_sia = {}, set()
    iupac_parts = defaultdict(list)
    glycoct = glycoct.replace("S1b:", "S\n1b:")
    for line in glycoct.split('\n'):
        if len(line) < 1:
            continue
        if line.startswith('RES'):
            residues = True
        elif line.startswith('LIN'):
            residues = False
        elif residues:
            parts = line.split(':')
            # monosaccharide
            if parts[0][-1] == 'b':
                res_id = int(parts[0][:-1])
                res_type = parts[1].split('-')[1] + parts[1].split('-')[0].replace('x', '?')
                ring, anomeric = parts[2].split('|')[0], parts[1].split('-')[-1]
                mods = re.findall(r'\|(\d+):([a-z]+)',
                                  line)  # ring-independent modifications, e.g., |1:aldi|6:d for an alditol of a 6-deoxy sugar
                deoxy = tuple(sorted(p for p, k in mods if k == 'd'))
                suffix = ('f' if ring.isdigit() and anomeric.isdigit() and int(ring) - int(anomeric) == 3 else '') + (
                    'A' if any(k == 'a' and p != '1' for p, k in mods) else '') + ('-ol' if any(k == 'aldi' for _, k in
                                                                                                mods) else '')  # 1:a is the acid of an ulosonic acid (Neu, Kdo), not a uronic acid
                clean_mono = multireplace(res_type, mono_replace)
                if 'keto' in line and '-HEX-' in parts[1] and res_type[:-1] in _GLYCOCT_KETOSE:
                    clean_mono = _GLYCOCT_KETOSE[res_type[:-1]] + clean_mono[
                        -1]  # 2-ketohexose, e.g. b-dara-HEX-2:5|2:keto -> Fruf
                elif len(deoxy) > 1 and '-HEX-' in parts[1]:
                    clean_mono = _GLYCOCT_DIDEOXY.get((res_type[:-1], deoxy), ''.join(p + 'd' for p in deoxy) + 'Hex') + \
                                 clean_mono[-1]  # 3,6-dideoxyhexoses have trivial names, else 4,6-dideoxy -> 4d6dHex
                elif len(deoxy) == 1 and 'keto' not in line:
                    clean_mono = _GLYCOCT_6DEOXY[clean_mono[:-1]] + clean_mono[-1] if deoxy[0] == '6' and clean_mono[
                        :-1] in _GLYCOCT_6DEOXY else deoxy[
                                                         0] + 'd' + clean_mono  # 6-deoxy sugars get trivial names, else x-HEX-x:x|6:d -> 6dHex
                if suffix:
                    clean_mono = clean_mono[:-1] + suffix + clean_mono[-1]
                residue_dic[res_id] = clean_mono
            # modification
            elif parts[0][-1] == 's':
                sub_id = int(parts[0][:-1])
                matched = next(
                    (m for m in re.finditer(r'(\d+)[do]\((-?\d+)\+\d+\)(\d+)n', glycoct) if int(m.group(3)) == sub_id),
                    None)
                res_id, pos = (int(matched.group(1)), matched.group(2)) if matched else (max(residue_dic.keys()), '-1')
                res_type = multireplace(parts[1], sub_replace)
                if residue_dic[res_id].startswith('Neu') and res_type[0] == 'N':
                    n_sia.add(res_id)
                if pos.isdigit() and res_type[0] == 'O':
                    res_type = pos + res_type[1:]  # sulfate at 6 -> 6S
                elif pos not in ('-1', '2', '5') and res_type[0] == 'N':
                    res_type = pos + res_type  # N-substituent off its canonical carbon, e.g., Neu5Ac9NAc
                elif res_type in ('NAc', 'NGc') and residue_dic[res_id].startswith('Neu'):
                    res_type = '5' + res_type[1:]  # the N-acyl of Neu5Ac and Neu5Gc
                cut = -4 if residue_dic[res_id][-4:-1] == '-ol' else -1  # keep alditol suffix trailing
                body = residue_dic[res_id][:cut] + res_type
                if body.startswith('Neu') and re.fullmatch(r'(?:\d+[A-Z][a-z]*)+', body[
                    3:]):  # positional order whatever order the substituents are listed in, Neu4Ac5Ac
                    body = 'Neu' + ''.join(sorted(re.findall(r'\d+[A-Z][a-z]*', body[3:]),
                                                  key = lambda x: int(re.match(r'\d+', x).group())))
                residue_dic[res_id] = body + residue_dic[res_id][cut:]
        # linkage
        elif len(line) > 0:
            line = re.sub(r"\d+(?:\|\d+)+", lambda m: '/'.join(sorted(m.group().split('|'), key = int)),
                          line.replace('-1', '?'))  # alternative positions, 3|6 to 3/6
            parts = re.findall(r'(\d+)[do]\(([\d?/]+)\+([\d?/]+)\)(\d+)', line)[0]
            parent_id, child_id = int(parts[0]), int(parts[3])
            if child_id in residue_dic:  # a substituent was already merged into its residue, so it is no linkage
                iupac_parts[parent_id].append((f"{'?' if '/' in parts[2] else parts[2]}-{parts[1]}", child_id))
    return {k: 'Kdn' + v[3:] if v.startswith('Neu') and k not in n_sia else v for k, v in
            residue_dic.items()}, iupac_parts  # a nonulosonic acid without N-substituent, also with O-substituents (Kdn8Me, Kdn5Ac), is Kdn


def _reducing_end(kids: dict, # {residue: [(linkage such as '1-4', child)]}, turned around in place where the other end is written last
                  root: str | int, # Residue the record starts from
                  label: Callable # Gives a residue's monosaccharide with its anomer as the last character
                  ) -> str | int: # Residue to write as the reducing end
    "Choose the reducing end of a non-reducing sugar such as sucrose as smiles_to_iupac does, as WURCS and GlycoCT order residues by rules of their own"
    from glycowork.motif.smiles import _anomeric_position, _seniority, _split_token
    for link, child in kids.get(root, []):
        (donor, group), acceptor = re.fullmatch(r'(\d*)(.*)', link.split('-')[0]).groups(), link.split('-')[1]  # 1P-1 is a phosphodiester between both anomeric carbons
        try:
            if any(_split_token(label(node)[:-1])[3] in ('-ol', '-onic') or _anomeric_position(label(node)[:-1]) != int(carbon) for node, carbon in ((root, acceptor), (child, donor))):
                continue
            ranks = [_seniority(label(node)[:-1], label(node)[-1], [int(re.match(r'\d*', position.split('-')[1]).group() or 99) for position, other in kids.get(node, []) if other != child]) for node in (root, child)]
        except ValueError:  # an unknown position, or a residue without a defined structure, such as Sia
            continue
        if ranks[1] < ranks[0]:
            kids[root].remove((link, child))
            kids[child].append((f'{acceptor}{group}-{donor}', root))
            return child
    return root


def glycoct_build_iupac(iupac_parts: dict[int, list[tuple[str, int]]], # IUPAC format components
                        residue_dic: dict[int, str] # Residue mappings
                        ) -> str: # IUPAC-condensed format
    "Build IUPAC string from GlycoCT components"

    def subtree(node, seen):
        branches = sorted((subtree(c, seen | {c}) + f"({l})" for l, c in iupac_parts.get(node, []) if c not in seen),
                          key = lambda b: (-b.count('('), b))
        return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + residue_dic[node]

    root = _reducing_end(iupac_parts, min(residue_dic.keys()), residue_dic.get)
    return subtree(root, {root})


def glycoct_to_iupac(glycoct: str # Glycan in GlycoCT format
                     ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from GlycoCT to barebones IUPAC-condensed format"
    floating_part, floating_bits = '', []
    global_replace = {'dman-OCT': 'Kdo'}
    glycoct = multireplace(glycoct, global_replace)
    if len(glycoct.split("UND")) > 1:
        floating_bits = [(f.split('RES')[0], "RES" + f.split('RES')[1]) for f in glycoct.split("UND")[2:]]
        glycoct = glycoct.split("UND")[0]
    residue_dic, iupac_parts = glycoct_to_iupac_int(glycoct, _GLYCOCT_MONO, _GLYCOCT_SUB)
    floating_specs = []
    for header, f in floating_bits:
        residue_dic_f, iupac_parts_f = glycoct_to_iupac_int(f, _GLYCOCT_MONO, _GLYCOCT_SUB)
        part = glycoct_build_iupac(iupac_parts_f, residue_dic_f)
        hit_p, hit_l = re.search(r'ParentIDs:([\d|]+)', header), re.search(
            r'SubtreeLinkageID\d+:\w\((-?\d+)\+(-?\d+)\)', header)
        parents = [int(x) for x in hit_p.group(1).split('|')] if hit_p else []
        pos_p, pos_c = (hit_l.group(1), hit_l.group(2)) if hit_l else ('-1', '1')
        floating_specs.append((part, parents, f"{'?' if pos_c == '-1' else pos_c}-{'?' if pos_p == '-1' else pos_p}"))
    # Composition-like records: residues without residue-residue linkages become floating bits
    components, seen = [], set()
    for r in sorted(residue_dic):
        if r in seen:
            continue
        stack, comp = [r], []
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            comp.append(n)
            stack += [c for _, c in iupac_parts.get(n, [])] + [p for p, kids in iupac_parts.items() if any(c == n for _, c in kids)]
        components.append(sorted(comp))
    if len(components) > 1:
        components.sort(key = lambda c: (-len(c), c[0]))
        for comp in components[1:]:
            res_c = {k: residue_dic[k] for k in comp}
            parts_c = defaultdict(list, {k: iupac_parts[k] for k in comp if k in iupac_parts})
            floating_specs.append((glycoct_build_iupac(parts_c, res_c), [], '1-?'))
        residue_dic = {k: residue_dic[k] for k in components[0]}
        iupac_parts = defaultdict(list, {k: iupac_parts[k] for k in components[0] if k in iupac_parts})
        floating_specs = [(part, [p for p in parents if p in residue_dic], link) for part, parents, link in floating_specs]
    # Build the IUPAC-condensed string
    pattern = re.compile(r'([ab\?])\(')
    iupac = pattern.sub(r'(\1', glycoct_build_iupac(iupac_parts, residue_dic)[:-1].replace('-olo(',
                                                                                           '-ol('))  # an inner alditol (anomer o) has no anomer to move into its linkage
    iupac = re.sub(r'(\?)(?=S|P|Me)', 'O', iupac)
    iupac = re.sub(r'([1-9\?O](S|P|Ac|Me))NAc', r'NAc\1', iupac)
    if ']' in iupac and iupac.index(']') < iupac.index('['):
        iupac = iupac.replace(']', '', 1)
    iupac = iupac.replace('[[', '[').replace(']]', ']')
    if floating_specs:
        from glycowork.motif.graph import _glycan_graph, resolve_anchor
        parent_of = {c: (p, l) for p, kids in iupac_parts.items() for l, c in kids}

        def gct_subtree(n, depth, extra = ''):
            kids = iupac_parts.get(n, []) if depth > 0 else []
            branches = ([extra] if extra else []) + [f"{gct_subtree(c, depth - 1)}({l})" for l, c in kids]
            return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + residue_dic[n]

        def gct_rootward(n, radius):
            chain = ''
            for _ in range(radius):
                if n not in parent_of:
                    break
                n, l = parent_of[n][0], parent_of[n][1]
                chain += f"({l}){residue_dic[n]}"
            return chain

        main_graph = _glycan_graph(iupac)
        for part, parents, linkage in floating_specs:
            alternatives = []
            for pid in parents:
                for radius in range(4):
                    context = pattern.sub(r'(\1', gct_subtree(pid, radius)[:-1] + '^' + residue_dic[pid][-1] + gct_rootward(pid, radius))[:-1]
                    if len(resolve_anchor(main_graph, context)) == 1:
                        alternatives.append(pattern.sub(r'(\1', gct_subtree(pid, radius, extra = f"{part[:-1]}^{part[-1]}({linkage})") + gct_rootward(pid, radius))[:-1])
                        break
            if alternatives and len(alternatives) == len(parents) and len(alternatives) * 3 <= len(residue_dic):
                floating_part += '{' + '|'.join(alternatives) + '}'
            else:
                floating_part += '{' + pattern.sub(r'(\1', f"{part}({linkage})") + '}'
    return floating_part + iupac


def glycan_to_glycoct(glycan: str # Glycan in IUPAC-condensed format
                      ) -> str: # Glycan in GlycoCT condensed format
    "Convert glycan from IUPAC-condensed to GlycoCT condensed format, e.g., for GlycoWorkbench, glypy, or GlyTouCan registration"
    from glycowork.motif.graph import glycan_to_nxGraph
    if '{' in glycan or glycan.startswith('['):
        raise ValueError(f"'{glycan}' has floating parts or is a repeating unit, which glycan_to_glycoct does not write.")
    glycan = sanitize_iupac(glycan)
    graph = glycan_to_nxGraph(glycan)
    labels = dict(graph.nodes(data = 'string_labels'))
    res, lin, ids = [], [], {}
    stack = [max(graph.nodes)]  # the reducing end is the highest node, and edges run from parent via linkage to child
    while stack:
        node = stack.pop()
        if not (m := re.fullmatch(rf"(?:([DL])-)?({'|'.join(_GLYCOCT_BASETYPE)})(f?)(NAc|NGc|NS|N|)(A?)((?:[\dO](?:S|P|Ac|Gc|Me))*)(-ol)?", labels[node])):
            raise ValueError(f"'{labels[node]}' in '{glycan}' is not a monosaccharide that glycan_to_glycoct can write.")
        dl, stem, ring, nsub, uronic, mods, alditol = m.groups()
        stereo, superclass, c1, extra = _GLYCOCT_BASETYPE[stem]
        stereo = (dl.lower() + stereo[1:] if dl else stereo) + '-'
        parent = next(graph.predecessors(node), None)
        anomer, donor, acceptor = re.fullmatch(r'([ab?]?)([\d?])-([\d?/]+)', labels[parent]).groups() if parent is not None else ('x', str(c1), '?')
        ids[node] = len(res) + 1
        ring_close = '0:0' if alditol else f"{c1}:{c1 + (3 if ring else 4)}"
        modifiers = sorted(extra.split('|')[1:] + (['6:a'] if uronic else []) + (['1:aldi'] if alditol else []), key = lambda k: int(k.split(':')[0]))  # GlycoCT lists them by position
        res.append(f"{ids[node]}b:{'o' if alditol else {'a': 'a', 'b': 'b'}.get(anomer, 'x')}-{stereo if stem != 'Hex' else ''}{superclass}-{ring_close}{''.join('|' + k for k in modifiers)}")
        if parent is not None:
            lin.append(f"{len(lin) + 1}:{ids[next(graph.predecessors(parent))]}o({acceptor.replace('/', '|').replace('?', '-1')}+{donor.replace('?', '-1')}){ids[node]}d")
        subs = [({'NAc': 'n-acetyl', 'NGc': 'n-glycolyl', 'NS': 'n-sulfate', 'N': 'amino'}[nsub], '2', 'd')] if nsub else []
        linked = ({donor} if parent is not None else set()) | {re.fullmatch(r'[ab?]?[\d?]-([\d?/]+)', labels[link]).group(1) for link in graph.successors(node)}
        if stem != 'Neu' and any(p in linked for p, _ in re.findall(r'(\d)(S|P|Ac|Gc|Me)', mods)):  # GlcNAc1P(a1-6)Man or GlcNAc(b1-6)Man6P: a phosphodiester would put the phosphate and the glycosidic bond on one oxygen
            raise ValueError(f"'{labels[node]}' in '{glycan}' carries a substituent on a linked position (a phosphodiester), which glycan_to_glycoct cannot write.")
        for p, s in re.findall(r'([\dO])(S|P|Ac|Gc|Me)', mods):
            n_linked = stem == 'Neu' and p == '5'  # Neu5Ac and Neu5Gc carry their N-substituent at C5; O-substituents replace the hydroxyl at their position, -1 if unknown (GlcNAcOS)
            subs.append((('n-' if n_linked else '') + {'S': 'sulfate', 'P': 'phosphate', 'Ac': 'acetyl', 'Gc': 'glycolyl', 'Me': 'methyl'}[s], p.replace('O', '-1'), 'd' if n_linked else 'o'))
        if stem == 'Neu' and not any(k == 'd' for _, _, k in subs):
            raise ValueError(f"'{labels[node]}' in '{glycan}' is a sialic acid without N-substituent; glycan_to_glycoct writes Neu5Ac, Neu5Gc, and Kdn.")
        for name, pos, kind in subs:
            res.append(f"{len(res) + 1}s:{name}")
            lin.append(f"{len(lin) + 1}:{ids[node]}{kind}({pos}+1){len(res)}n")
        stack += sorted((c for linkage in graph.successors(node) for c in graph.successors(linkage)), reverse = True)
    return 'RES\n' + '\n'.join(res) + ('\nLIN\n' + '\n'.join(lin) if lin else '')


def glycoctxml_to_iupac(glycan_xml: str # GlycoCT XML format string
                        ) -> str: # Basic IUPAC-condensed format
    """Convert GlycoCT XML format to basic IUPAC-condensed format"""
    import xml.etree.ElementTree as ET
    sugar = ET.fromstring(glycan_xml.strip())
    ring = lambda e, key: e.get(key, '-1').replace('-1', 'x')
    positions = lambda link, tag: '|'.join(p.get('pos', '-1') for p in link.iter(tag)) or '-1'
    res = [f"{e.get('id')}b:{e.get('anomer', 'x')}-{''.join(s.get('type') + '-' for s in e.iter('stemtype'))}{e.get('superclass', 'hex').upper()}-{ring(e, 'ringStart')}:{ring(e, 'ringEnd')}"
           + ''.join(f"|{m.get('pos_one')}{',' + m.get('pos_two') if m.get('pos_two') else ''}:{m.get('type')}" for m in e.iter('modification'))
           if e.tag == 'basetype' else f"{e.get('id')}s:{e.get('name')}" for e in sugar.find('.//residues')]  # the RES and LIN lines of GlycoCT condensed, so deoxy, uronic, keto, ring size and alternative positions read as there
    lin = [f"{i}:{c.get('parent')}{l.get('parentType', 'o')}({positions(l, 'parent')}+{positions(l, 'child')}){c.get('child')}{l.get('childType', 'd')}"
           for i, (c, l) in enumerate(((c, c.find('linkage')) for c in sugar.iter('connection')), 1)]
    return glycoct_to_iupac('RES\n' + '\n'.join(res) + ('\nLIN\n' + '\n'.join(lin) if lin else ''))


def get_mono(token: str # WURCS monosaccharide token
             ) -> str: # Monosaccharide with anomeric state
    "Map WURCS token to monosaccharide with anomeric state"
    if token.startswith('u') and 'U' in token.partition('_')[0]:  # unknown ring on a backbone whose carbonyl position is unknown too (uU122h, u2U22h): no residue to name, as the rewrites below would invent an anhydro bridge
        raise ValueError(f"WURCS monosaccharide token '{token}' has an unknown ring and carbonyl position, so this WURCS string cannot be converted to IUPAC-condensed.")
    if token.startswith('u'):  # open/unknown ring form: give it an explicit pyranose skeleton to look up
        skeleton, _, mods = token.partition('_')
        token = 'a' + skeleton[1:] + '-1x_1-5' + (f'_{mods}' if mods else '')
    if 'U' in token.partition('_')[0]:  # open-chain ketose (AUd...): its 2,6-pyranose, the ring part right after the backbone and before any substituent
        skeleton, _, mods = token.partition('_')
        token = skeleton.replace('U', 'a') + '-2x_2-6' + (f'_{mods}' if mods else '')
    head, *parts = token.split('_')
    bridges = [p for p in parts[1 if '-' in head else 0:] if re.fullmatch(r'\d+-\d+', p)] if token not in monosaccharide_mapping else []  # bridges besides the ring are anhydro forms (2,7-Anhydro-Kdo, 1,5-Anhydro-Glc-ol), read on their parent
    token = '_'.join([head] + [p for p in parts if p not in bridges])
    anomer = m.group(1) if (m := re.match(r'[^-_]+-[\d?]([abx?])', token)) else ''  # alditols have no anomeric part, whose position holds a stereocode instead
    if token in monosaccharide_mapping:
        mono = monosaccharide_mapping[token]
    else:
        mono = monosaccharide_mapping.get(f"{token}-1x_1-5", None)
        for a in ['a', 'b', 'x']:
            if anomer and a != anomer:
                token = token[:token.index('_')-1] + a + token[token.index('_'):]
                mono = monosaccharide_mapping.get(token, None)
                if mono:
                    break
        if not mono:  # untabulated token: resolve the bare skeleton and re-apply its substituents
            chunks = _WURCS_MODSPLIT.split(token)
            stem = re.sub(r'(-[12])(.)(_)', r'\g<1>x\g<3>', chunks[0], count = 1)
            descriptor, sep, rest = stem.partition('-')
            stem = descriptor[0] + descriptor[1:].translate(
                _WURCS_HLOSE) + sep + rest  # 5-8 mark substituted carbons; look up the plain stereocode
            base = monosaccharide_mapping.get(stem) or monosaccharide_mapping.get(stem.replace('_1-?', '_1-5', 1))
            amines = []
            if not base and not _WURCS_BACKBONES:  # every skeleton smiles.py builds for lib, both enantiomers, the shortest name first (Qui before 6dGlc)
                from glycowork.motif.smiles import _split_token, _SKELETON_RE, SKELETONS
                for name in sorted(lib, key = lambda t: (len(t), t)):
                    try:
                        skeleton, _, enantiomer, form, _ = _split_token(name)
                        systematic = skeleton not in SKELETONS and (sk := _SKELETON_RE.fullmatch(skeleton)) and sk.group(5) and not sk.group(1)
                        for dl in ('D', 'L') if systematic else (enantiomer, 'D', 'L'):  # a systematic name states its enantiomer (D-4dAraHex), as smiles_to_iupac writes it
                            code, _, ring, holders = _wurcs_backbone(skeleton, enantiomer = dl, form = form)
                            _WURCS_BACKBONES.setdefault((code, ring, holders), (f"{dl}-" if dl else '') + skeleton + form)
                    except ValueError:  # wildcards, and skeletons that are branched, decorated, or unknown to smiles.py
                        continue
            if not base and (m := re.fullmatch(r'([^-_]+)(?:-\dx_(\d)-(\d))?', stem)):  # skeletons wurcs_tokens.json lacks (Leg, Dha, Ko), first with every amine position as the skeleton's (Pse5Ac7Fo, written as on Neu5Ac)
                ring = (int(m.group(2)), int(m.group(3))) if m.group(2) else None
                positions = tuple(sorted(int(p) for p, _, chem in (c.partition('*') for c in chunks[1:]) if chem[:1] == 'N' and p.isdigit()))
                code = m.group(1)
                lookup = lambda c: _WURCS_BACKBONES.get((c, ring, positions)) or _WURCS_BACKBONES.get((c, ring, ()))
                # an acid the table lacks (D-2dAraHexA, ad122A) is read from its skeleton with the primary alcohol; not an alditol, nor a skeleton of unknown configuration (axxxxA), which stays HexA
                if not lookup(code) and code.endswith('A') and 'x' not in code and (alcohol := lookup(code[:-1] + 'h')) and not alcohol.endswith('-ol'):
                    code = code[:-1] + 'h'
                base = lookup(code)
                amines = [str(p) for p in positions] if base and (code, ring, positions) in _WURCS_BACKBONES else []
                if base and code != m.group(1):  # the acid of an aldonic acid is the aldaric acid (D-Ara-onic to D-Ara-aric), of a ulosonic acid the ulosaric acid
                    base = base[:-len('-ulosonic')] + '-ulosaric' if base.endswith('-ulosonic') else base[:-len('-onic')] + '-aric' if base.endswith('-onic') else base + 'A'
            if not base and len(
                    descriptor) == 6:  # dideoxyhexose without a tabulated stereocode, e.g. a12d1m -> 4d6dHex
                deoxy = sorted([str(i + 1) for i, c in enumerate(descriptor) if c == 'd'] + (
                    ['6'] if descriptor.endswith('m') else []))
                base = ''.join(f'{p}d' for p in deoxy) + 'Hex' if len(deoxy) > 1 else None
            if not base and re.fullmatch(r'h[1-4dx]+[hm]', stem):  # untabulated alditol: the alditol of its aldose
                parent = monosaccharide_mapping.get(f"a{stem[1:]}-1x_1-5") or monosaccharide_mapping.get(f"a{stem[1:]}-1x_1-4", '').removesuffix('f')
                base = parent + '-ol' if parent and not parent.endswith(('-ol', '-onic')) else None
            if not base and '_1-4' in stem:  # untabulated furanose: derive from the tabulated pyranose
                pyranose = monosaccharide_mapping.get(stem.replace('_1-4', '_1-5', 1))
                base = re.sub('[A-Z][a-z]{2}', lambda m: m.group() + 'f', pyranose, count = 1) if pyranose else None
            tail = next((t for t in ('-ol', '-onic', '-ulosonic', '-aric', '-ulosaric') if base and base.endswith(t)), '')
            base, mods = base[:len(base) - len(tail)] if base and tail else base, []
            for m in (chunks[1:] if base else []):
                pos, _, chem = m.partition('*')
                suffix, pos = next((name for name, group in _WURCS_CARBOXYL.items() if group == chem and pos.isdigit() and descriptor[int(pos) - 1:int(pos)] == 'A'), None) or _WURCS_MOD.get(chem), pos.replace('|', '/')  # an amide on the carboxyl of a uronic or ulosonic acid has a name of its own (GlcA6EtN, GlcA6GroN)
                if not suffix:
                    base = None
                    break
                if suffix[0] != 'N':
                    mods.append(('O' if pos == '?' and suffix in ('S', 'P', 'Ac', 'Me', 'Et', 'Gc', 'Fo', 'Lac', 'PEtN', 'PCho', 'PP', 'PPEtN') else '' if pos == '?' else pos) + suffix)
                elif pos in amines:
                    mods.append(pos + suffix[1:] if suffix != 'N' else '')
                elif base in ('Kdn', 'Neu') and pos == '5' and chem in _WURCS_SIA_N:
                    base = _WURCS_SIA_N[chem]
                else:
                    base += suffix if pos in ('2', '?') else pos + suffix
            mono = base + ''.join(mods) + tail if base else None
        if not mono and len(token.split('-')[0]) == 6:  # unknown stereochemistry, e.g., a21FFA -> axxxxA (HexA)
            mono = monosaccharide_mapping.get(f"axxxx{token.split('-')[0][-1]}-1x_1-5", None)
        if not mono:
            raise ValueError(
                f"WURCS monosaccharide token '{token}' is not supported yet, so this WURCS string cannot be converted to IUPAC-condensed; please report the token as an issue at https://github.com/BojarLab/glycowork/issues.")
    mono = ''.join(f"{b.replace('-', ',')}-Anhydro-" for b in bridges) + multireplace(mono, COMMON_ENANTIOMER)  # a default enantiomer goes unstated (All, not L-All), as in canonicalize_iupac
    mono += anomer if anomer and anomer in ['a', 'b'] else '?'
    return mono


def _wurcs_id(i: int # 1-based residue index
              ) -> str: # WURCS residue ID: a to z, A to Z, then aa, ab, ... (bijective base 52, as in WURCSFramework)
    "Residue ID of the i-th WURCS residue"
    return (_wurcs_id((i - 1) // 52) if i > 52 else '') + 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'[(i - 1) % 52]


def _wurcs_renumber_alditols(wurcs: str # Glycan in WURCS format, without its 'WURCS=2.0/' header
                             ) -> str: # The same glycan, with every alditol in _WURCS_FROM_C5 numbered from C1
    "Number an alditol that WURCS numbers from C5 from C1 again, in its backbone, substituents, and linkages, so its positions match its glycowork name"
    res_start, res_end = wurcs.index('['), wurcs.rindex(']') + 1
    tokens = wurcs[res_start:res_end].strip('[]').split('][')
    lengths = {i + 1: len(head) for i, token in enumerate(tokens) if (head := token.partition('_')[0]) in _WURCS_FROM_C5}
    if not lengths:
        return wurcs

    def renumber(text, n):  # positions come before the '*' of a substituent, the MAP after it has none
        positions, star, chem = text.partition('*')
        return re.sub(r'\d+', lambda m: str(n + 1 - int(m[0])), positions) + star + chem

    tokens = ['_'.join([_WURCS_FROM_C5[head]] + [renumber(part, lengths[i + 1]) for part in parts]) if i + 1 in lengths else token
              for i, (token, (head, *parts)) in enumerate((token, token.split('_')) for token in tokens)]
    connectivity, _, topology = wurcs[res_end + 1:].partition('/')
    flipped = {_wurcs_id(i + 1): lengths[int(num)] for i, num in enumerate(connectivity.split('-')) if num.isdigit() and int(num) in lengths}

    def relink(link):  # only the carbons of the renumbered residues change, as in a1-b5 for a = L-Ara-ol
        positions, star, chem = link.partition('*')
        return re.sub(r'([a-zA-Z]+)(\d+)', lambda m: m[1] + str(flipped[m[1]] + 1 - int(m[2])) if m[1] in flipped else m[0], positions) + star + chem

    return wurcs[:res_start] + '[' + ']['.join(tokens) + ']/' + connectivity + '/' + '_'.join(relink(link) for link in topology.split('_'))


def wurcs_to_iupac(wurcs: str # Glycan in WURCS format
                   ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from WURCS to barebones IUPAC-condensed format"
    wurcs = _wurcs_renumber_alditols(wurcs[wurcs.index('/') + 1:])
    pattern = r'(?<![a-zA-Z\d|])([a-zA-Z]+)\d(?:\|\1\d)+\}?(?!\|)|(?<![a-zA-Z\d|])[a-zA-Z]+(\d)(?:\|[a-zA-Z]+\2)+\}?(?!\|)'  # whole alternative groups only, so d4|d6|g4|g6 is not read as d4|d6; residues past the 52nd are aa, ab, ...; a group can follow '_' (a?|b?}*OCC/3=O), where \b fails
    additional_pattern = r'(?<![a-zA-Z\d|])[a-zA-Z]+[\d?](?:\|[a-zA-Z]+[\d?])+\}?'  # alternatives across residues and positions (d4|d6|g4|g6) leave the part floating

    def replacement(match):
        text = match.group(0)
        if '|' in text and text[-1].isdigit():  # Case like r3|r6
            return match.group(1) + '*'.join(re.findall(r'\d+', text))
        return f'{match.group(1)}?' if match.group(1) else f'?{match.group(2)}'

    wurcs = re.sub(pattern, replacement, wurcs)
    wurcs = re.sub(additional_pattern, '?', wurcs)
    wurcs = re.sub(r'([a-zA-Z]+[\d\?])\*O([PS])O\*\/3(=?)O\/3\=O', r'\1\2', wurcs)  # phospho/sulfo-linkages
    res_end = wurcs.rindex(
        ']') + 1  # residue block can contain '/', so delimit it by brackets instead of splitting on '/'
    monosaccharides = wurcs[wurcs.index('['):res_end].strip('[]').split('][')
    connectivity, _, topology = wurcs[res_end + 1:].partition('/')
    topology, connectivity = topology.split('_'), connectivity.split('-')
    if any('~' in link or link.count('-') > 1 for link in topology):
        raise ValueError(f"'{wurcs}' has repeating units or linkages bridging more than two residues, which IUPAC-condensed cannot express.")
    if bridge := next((link for link in topology if re.search(r'-[^*]*\*(?!\d+(?:\*\d+)*[PS]?$)', link)), None):  # a6-b1*S*, a thioglycoside, or a6n1-b1n2*1OCC...*2, a linker; b3*6 are alternative positions
        raise ValueError(f"WURCS linkage '{bridge}' is not supported, so '{wurcs}' cannot be converted to IUPAC-condensed.")
    substituents = ''
    for pos, _, chem in (link.partition('*') for link in topology if link and '-' not in link.partition('*')[0]):  # a substituent on alternative residues (a?|b?}*OCC/3=O, c4|d4}*OSO/3=O/3=O) floats, as {OAc} or {4S}
        if chem not in _WURCS_MOD:
            raise ValueError(f"WURCS substituent '{chem}' is not supported yet, so '{wurcs}' cannot be converted to IUPAC-condensed.")
        substituents += '{' + (re.sub(r'[a-zA-Z?|]', '', pos) or 'O') + _WURCS_MOD[chem] + '}'
    topology = [link for link in topology if not link or '-' in link.partition('*')[0]]
    connectivity = {_wurcs_id(i + 1): int(num) for i, num in enumerate(connectivity)}
    if len(connectivity) > 1 and not any(link.split('-')[0].rstrip('0123456789?') in connectivity for link in topology if '-' in link):
        monos = [get_mono(monosaccharides[i - 1]) for i in
                 connectivity.values()]  # composition-like record, fully ambiguous linkages
        return substituents + ''.join('{' + f"{m[:-1]}({m[-1]}1-?)" + '}' for m in monos[1:]) + monos[0][:-1]
    kids, floaty = defaultdict(list), []
    for link in topology:
        if '-' not in link:
            return get_mono(monosaccharides[0]).removesuffix('?')
        (source, source_carbon), (target, target_carbon) = (re.fullmatch(r'([a-zA-Z]*)(.*)', side).groups() for side in link.split('-'))  # residue indices go past z (A, ..., Z, aa, ab, ...)
        if not target:
            floaty.append((source, target_carbon[1:]))
            continue
        if '*' in target_carbon or '?' in target_carbon:  # ultra-narrow wildcards and unknown anomeric carbon flip donor and acceptor
            kids[target].append((f"{source_carbon}-{target_carbon.replace('*', '/')}", source))
        else:
            kids[source].append((f"{target_carbon}-{source_carbon}", target))

    def subtree(node, seen):
        branches = sorted((subtree(c, seen | {c}) + f"({l})" for l, c in kids.get(node, []) if c not in seen),
                          key = lambda b: (-b.count('('), b))
        return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + get_mono(
            monosaccharides[connectivity[node] - 1])

    children = [c for kid in kids.values() for _, c in kid] + [n for n, _ in floaty]
    attached = set(children)
    root = next((n for n in connectivity if n not in attached), None)
    if root is None or len(children) > len(attached):  # a cyclodextrin closes its ring donor first (a1-g4), which leaves a residue with two parents rather than none
        raise ValueError(f"'{wurcs}' is cyclic, which IUPAC-condensed cannot express.")
    root = _reducing_end(kids, root, lambda node: get_mono(monosaccharides[connectivity[node] - 1]))
    floating_part = ''.join('{' + f"{subtree(n, {n})}(1-{pos})" + '}' for n, pos in
                            floaty)  # a floating bit can be a whole subtree, not just its attachment residue
    iupac = re.sub(r'(-ol)?([ab?])\((\d+)([PS])-', r'\3\4\1\2(\3-', (substituents + floating_part + subtree(root, {root}))[:-1])  # a phosphodiester is written on its donor, GlcNAc1P(a1-6)Man or Rib5P-ol(5-1)Rib-ol
    iupac = re.sub(r'(-ol)?([ab?])\(([\d?]+)-([\d?/]+)([PS])\)', lambda m: f"{m[3].replace('?', 'O')}{m[5]}{m[1] or ''}{m[2]}({m[3]}-{m[4]})", iupac)  # with open positions too, GalOP(?1-?)Rib-ol
    return re.sub(r'([ab?])\(', r'(\1', iupac).replace('-ol(?', '-ol(')  # an alditol has no anomer


@lru_cache(maxsize = 4096)
def _wurcs_backbone(skeleton: str, # Skeleton as smiles._split_token returns it, e.g., Glc, Neu, LDManHep, D-6dAraHex without the D-
                    enantiomer: str = '', # 'D', 'L', or '' for glycowork's default of that skeleton
                    form: str = '' # '' for the ring, '-ol' for the alditol, '-onic' for the aldonic acid, '-ulosonic' for a systematic ulosonic acid
                    ) -> tuple: # (SkeletonCode, anomeric position, (ring start, ring end) or None, positions holding an amine)
    "Reads a WURCS backbone off the smiles.py template of a skeleton: each carbon's descriptor, its stereocentres by Fischer side (2 right, 1 left, C1 on top)"
    from glycowork.motif.smiles import _skeleton, _mirror, parse_smiles, _parity, _ATOM_RE
    template, _, hetero, default = _skeleton(skeleton, form)
    template = (_mirror(template) if enantiomer and enantiomer != default else template).replace('{a}', '').replace('{r}', '9').replace('{A}', 'O')
    pieces, smiles, slots = re.split(r'\{p(\d+)\}', template), '', {}
    for i, piece in enumerate(pieces):
        if i % 2:
            slots[len(_ATOM_RE.findall(smiles))] = int(piece)  # a slot follows its carbon, so its atom index names that carbon's position
            piece = hetero.get(int(piece), 'O')
        smiles += piece
    atoms, bonds, _, neighbors = parse_smiles(smiles)
    adjacent = defaultdict(list)
    for a, b, _ in bonds:
        adjacent[a].append(b)
        adjacent[b].append(a)
    carbons = [i for i, atom in enumerate(atoms) if atom[0] == 'C']
    chain = [c for c in carbons if sum(atoms[n][0] == 'C' for n in adjacent[c]) == 1][:1]
    while chain and (step := [n for n in adjacent[chain[-1]] if atoms[n][0] == 'C' and n not in chain]):
        chain.append(step[0])
    position = {next(n for n in adjacent[slot] if atoms[n][0] == 'C'): p for slot, p in slots.items()}
    chain = chain if all(chain.index(c) + 1 == p for c, p in position.items() if c in chain) else chain[::-1]
    ring_oxygen = next((i for i, atom in enumerate(atoms) if atom[0] == 'O' and sum(n in chain for n in adjacent[i]) == 2), None)
    extra = [i for i, atom in enumerate(atoms) if i not in chain and i not in slots and i != ring_oxygen and not (atom[0] == 'O' and len(adjacent[i]) == 1)]
    if len(chain) != len(carbons) or extra or any(chain.index(c) + 1 != p for c, p in position.items()) or any(o == 2 for a, b, o in bonds if a in chain and b in chain):
        raise ValueError(f"'{skeleton}' is branched, decorated or unsaturated, which a WURCS backbone does not hold")
    ring = tuple(sorted(chain.index(n) + 1 for n in adjacent[ring_oxygen])) if ring_oxygen is not None else None
    code = ''
    for i, c in enumerate(chain):
        het = [(n, o) for a, b, o in bonds for n in ((b,) if a == c else (a,) if b == c else ()) if n not in chain]
        if ring and i + 1 == ring[0]:
            code += 'a'
        elif i in (0, len(chain) - 1):
            code += 'A' if len(het) == 2 and any(o == 2 for _, o in het) else 'o' if het and het[0][1] == 2 else 'h' if het else 'm'
        elif any(o == 2 for _, o in het):
            code += 'O'
        elif not het:
            code += 'd'
        elif not atoms[c][2]:
            code += 'x'
        else:  # '@' with the neighbors read as (carbon above, H, substituent, carbon below) puts the substituent on the right, as in D-glyceraldehyde O=C[C@H](O)CO
            tag = atoms[c][2] if _parity(neighbors[c], [chain[i - 1], 'H', het[0][0], chain[i + 1]]) == 1 else ('@@' if atoms[c][2] == '@' else '@')
            code += '2' if tag == '@' else '1'
    return code, ring[0] if ring else 0, ring, tuple(sorted(p for p, atom in hetero.items() if atom == 'N'))


def _wurcs_ms(res: tuple # Residue as glycan_to_wurcs builds it: (SkeletonCode, anomeric position, anomeric symbol, ((positions), MAP) bridging positions, ((position, MAP), ...) with -1 for unknown)
              ) -> str: # UniqueRES string, e.g., a2122h-1b_1-5_2*NCC/3=O
    "Writes a WURCS residue with its MODs in WURCSExporter's order: more positions first, then by position (unknown last), then by MAP"
    code, apos, anomer, multi, subs = res
    mods = sorted([(list(ps), m) for ps, m in multi] + [([p], '*' + m) for p, m in subs], key = lambda m: (-len(m[0]), [(p == -1, p) for p in m[0]], m[1] != '', m[1]))
    return code + (f"-{apos}{anomer}" if apos else '') + ''.join('_' + '-'.join('?' if p == -1 else str(p) for p in ps) + mp for ps, mp in mods)


def _wurcs_edge_cmp(p1: list, # Positions of an edge, -1 if unknown
                    p2: list # Positions of the other edge
                    ) -> int: # Negative if p1 comes first
    "WURCSEdgeComparatorSimple: an unknown position first (and equal to any other unknown), more alternatives first, then lower positions"
    if p1[0] == -1 or p2[0] == -1:
        return (p1[0] != -1) - (p2[0] != -1)
    return len(p2) - len(p1) or next((a - b for a, b in zip(sorted(p1), sorted(p2)) if a != b), 0)


def _wurcs_mod_cmp(m1: tuple, # (MAP, [position per edge]) of a modification
                   m2: tuple # The other modification
                   ) -> int: # Negative if m1 comes first
    "Modification order of WURCSFramework's MonosaccharideComparator: shorter MAP, larger MAP string, fewer edges, then edge by edge"
    if c := len(m1[0]) - len(m2[0]) or (m1[0] < m2[0]) - (m1[0] > m2[0]) or len(m1[1]) - len(m2[1]):
        return c
    edges = cmp_to_key(lambda a, b: _wurcs_edge_cmp([a], [b]))
    return next((c for a, b in zip(sorted(m1[1], key = edges), sorted(m2[1], key = edges)) if (c := _wurcs_edge_cmp([a], [b]))), 0)


def glycan_to_wurcs(glycan: str # Glycan in IUPAC-condensed format
                    ) -> str: # Glycan in WURCS 2.0 format, e.g., WURCS=2.0/2,2,1/[a2122h-1x_1-5_2*NCC/3=O][a2112h-1b_1-5]/1-2/a4-b1
    "Convert glycan from IUPAC-condensed to WURCS 2.0 with residues and linkages in WURCSFramework's canonical order, as GlyTouCan writes them, e.g., for GlyTouCan registration or lookup"
    from glycowork.motif.graph import glycan_to_nxGraph
    from glycowork.motif.smiles import _split_token, ENANTIOMER, SKELETONS, GlycanSMILESError
    if '{' in glycan or glycan.startswith('['):
        raise ValueError(f"'{glycan}' has floating parts or is a repeating unit, which glycan_to_wurcs does not write.")
    glycan = sanitize_iupac(glycan)
    default_dl = lambda skeleton: ENANTIOMER.get(skeleton) or ENANTIOMER.get(skeleton.removesuffix('f'), 'D')
    if not _WURCS_SKELETONS:  # each skeleton's backbone, by majority over the wurcs_tokens.json entries built on it, its own unmodified entry first; relative (3/4) or unknown configurations and ring sizes are left out
        votes, bare = Counter(), set()
        for token, name in monosaccharide_mapping.items():
            head, *parts = token.split('_')
            code, _, anomeric = head.partition('-')
            rings = [p for p in parts if '*' not in p]
            if re.search(r'[34?UuQ]', code) or not re.fullmatch(r'\d[abx]', anomeric) or len(rings) != 1 or not re.fullmatch(r'\d-\d', rings[0]):
                continue
            try:
                skeleton, mods, enantiomer, form, anhydro = _split_token(name)
            except GlycanSMILESError:
                continue
            if not anhydro and not form and all(m != 'A' for _, m in mods):
                entry = ((skeleton, enantiomer or default_dl(skeleton)), (code, int(anomeric[0]), tuple(map(int, rings[0].split('-'))), () if mods else tuple(p for p in parts if re.fullmatch(r'\d\*C\w*', p))))
                votes[entry] += 1
                bare |= {entry} if not mods else set()
        for (key, value), _ in sorted(votes.items(), key = lambda kv: (kv[0] not in bare, -kv[1])):  # Fruf derivatives are often filed under Fru
            _WURCS_SKELETONS.setdefault(key, value)
    graph = glycan_to_nxGraph(glycan)
    labels = dict(graph.nodes(data = 'string_labels'))
    root, kids, bridges, anomers, residues, flipped = max(graph.nodes), {}, {}, {}, {}, {}
    score = lambda r: 20 * r[1] + sum((i + 1) * _WURCS_SCORE[0 < i < len(r[0]) - 1].get(c, 0) for i, c in enumerate(r[0]))  # Backbone.getBackboneScore(), lower first

    def phosphates(node):
        try:
            return {p for p, m in _split_token(labels[node])[1] if m == 'P'}
        except GlycanSMILESError:
            return set()

    for link in sorted(n for n in graph.nodes if re.match(r'[ab?]?[\d?]-', labels[n])):  # edges run from parent via linkage to child
        parent, child = next(graph.predecessors(link)), next(graph.successors(link))
        if not (m := re.fullmatch(r'([ab?]?)([\d?])-(P-)?([\d?/]+)', labels[link])):
            raise ValueError(f"'{labels[link]}' in '{glycan}' is not a linkage that glycan_to_wurcs can write.")
        anomer, donor, phospho, acceptor = m.groups()
        acceptor, donor = sorted(-1 if p == '?' else int(p) for p in acceptor.split('/')), -1 if donor == '?' else int(donor)
        if not phospho and donor in phosphates(child):  # a phosphodiester, written on the donor (GlcNAc1P(a1-6)Man) or on the acceptor (GlcNAc(b1-6)Man6P), is one linkage in WURCS
            bridges.setdefault(child, set()).add(donor)
            phospho = True
        elif not phospho and len(acceptor) == 1 and acceptor[0] in phosphates(parent):
            bridges.setdefault(parent, set()).add(acceptor[0])
            phospho = True
        kids.setdefault(parent, []).append((acceptor, donor, child, '*OPO*/3O/3=O' if phospho else ''))
        anomers[child] = {'a': 'a', 'b': 'b'}.get(anomer, 'x')
    for node in [root] + list(anomers):  # each residue as (SkeletonCode, anomeric position, anomeric symbol, ((positions), MAP) bridging positions, ((position, MAP), ...) with -1 for unknown)
        try:
            skeleton, mods, enantiomer, form, anhydro = _split_token(labels[node])
        except GlycanSMILESError as e:
            raise ValueError(f"'{labels[node]}' in '{glycan}' is not a monosaccharide that glycan_to_wurcs can write ({e}).") from None
        if form not in ('', '-ol', '-onic', '-ulosonic'):
            raise ValueError(f"'{labels[node]}' in '{glycan}' is a form that glycan_to_wurcs does not write.")
        try:  # the backbone of the molecule smiles.py builds; wurcs_tokens.json only where that skeleton is branched or decorated (D-Apif, Mur)
            code, apos, ring, amines = _wurcs_backbone(skeleton, enantiomer = enantiomer, form = form)
            branches = ()
        except ValueError:
            dl = enantiomer or default_dl(skeleton)
            if form not in ('', '-ol') or not (found := _WURCS_SKELETONS.get((skeleton, dl)) or _WURCS_SKELETONS.get((skeleton, {'D': 'L', 'L': 'D'}.get(dl)))) or (form and found[1] != 1):
                raise ValueError(f"'{labels[node]}' in '{glycan}' is not a monosaccharide that glycan_to_wurcs can write yet.") from None
            code, apos, ring, branches = ('h' + found[0][1:], 0, None, found[3]) if form else found  # the alditol of an aldose
            code, amines = code if (skeleton, dl) in _WURCS_SKELETONS else code.translate(str.maketrans('12', '21')), tuple(p for p, atom in SKELETONS.get(skeleton, ('', '', {}))[2].items() if atom == 'N')  # the mirror image flips every stereocentre
        multi = [(ring, '')] if ring else []
        subs = {int(b.split('*')[0]): b.split('*')[1] for b in branches} | dict.fromkeys(amines, 'N') | (
            {3: _WURCS_MAPS['Lac']} if skeleton == 'Mur' else {})  # Neu, Pse, Leg, and Mur carry their amines in the skeleton, Mur also its 3-O-lactyl
        unknown, previous = [], ''
        if ring and any(j == ring[1] for _, j in anhydro):  # a bridge to the ring-closing carbon (2,5-Anhydro-Man) leaves no ring, written as one of unknown size like GlyTouCan does
            multi[0] = ((multi[0][0][0], -1), '')
        multi += [((i, j), '') for i, j in anhydro]
        if len(pyr := sorted(p for p, mod in mods if mod == 'Pyr')) == 2:  # 4,6-pyruvate ketal
            multi.append((tuple(pyr), '*OC^XO*/3CO/6=O/3C'))
            mods = [(p, mod) for p, mod in mods if mod != 'Pyr']
        for pos, mod in mods:
            if mod == 'A':
                code, previous = code[:-1] + 'A', mod
                continue
            if mod not in _WURCS_MAPS and mod[0] == 'O' and mod[1:] in _WURCS_MAPS:
                pos, mod = None, mod[1:]
            elif pos is None and mod[0] == 'N':  # an unnumbered amine makes a uronic acid its amide (GlcAN), acylates the skeleton's amine (LegNAc), or sits on C2 of an aldose or its alditol (GlcNAc, L-GulANAc, GlcNAc-ol), else its position is unknown
                pos = len(code) if previous == 'A' and mod == 'N' else next((p for p, held in sorted(subs.items()) if held == 'N'), 2 if apos < 2 and 2 not in subs else None)
                previous = mod
            if mod in _WURCS_CARBOXYL and (code[pos - 1:pos] == 'A' if pos else previous == 'A' and mod not in _WURCS_MAPS):  # on the carboxyl of a uronic or ulosonic acid, EtN is ethanolamine's amide (GlcA6EtN), not its ether, and GroN serinol's, also written without its position (GlcAGroN)
                subs[pos or len(code)] = _WURCS_CARBOXYL[mod]
                continue
            if mod not in _WURCS_MAPS:
                raise ValueError(f"'{labels[node]}' in '{glycan}' carries '{mod}', which glycan_to_wurcs cannot write yet.")
            if pos is None:
                unknown.append(_WURCS_MAPS[mod])
            elif mod == 'P' and pos in bridges.get(node, ()):
                continue
            elif subs.get(pos) == 'N':
                subs[pos] = _WURCS_MAPS[mod] if mod[0] == 'N' else 'N' + _WURCS_MAPS[mod][1:]  # an acyl, sulfate, or methyl on an amine, as in Neu5Ac or MurNAc
            elif pos in subs:
                raise ValueError(f"'{labels[node]}' in '{glycan}' has two modifications on position {pos}, which glycan_to_wurcs cannot write.")
            else:
                subs[pos] = _WURCS_MAPS[mod]
        if form in ('-ol', '-onic'):
            inv = code[::-1].translate(str.maketrans('12345678', '21436587'))  # an open chain is numbered from the end with the lower backbone score (L-Glc-ol is D-Gul-ol, GalA-ol is L-Gal-onic), as WURCSFramework's invertBackbones does without looking at substituents
            if score((code, 0)) > score((inv, 0)) or (score((code, 0)) == score((inv, 0)) and inv > code):
                flipped[node] = lambda p, n = len(code): n + 1 - p if p > 0 else p
                code, multi, subs = inv, [(tuple(sorted(map(flipped[node], ps))), mp) for ps, mp in multi], {flipped[node](p): mp for p, mp in subs.items()}
        residues[node] = (code, apos, anomers.get(node, 'x') if apos else '', tuple(multi), tuple(sorted(subs.items())) + tuple((-1, m) for m in unknown))

    def seq_cmp(s1, s2):  # WURCSVisitorCollectSequenceComparator: first linkage position, more nodes, deeper, more terminals, fewer branches, deeper branching points, then edge by edge and node by node
        multi = lambda e1, e2: len(e1) - len(e2) or next((c for a, b in zip(e1, e2) if (c := _wurcs_edge_cmp(a, b))), 0)
        if c := multi(s1.edges[0], s2.edges[0]) or next((c for c in (len(s2.nodes) - len(s1.nodes), s2.depth - s1.depth, s2.terminal - s1.terminal, s1.branches - s2.branches,
                                                                     *(b - a for a, b in zip(s1.points, s2.points))) if c), 0):
            return c
        key = cmp_to_key(_wurcs_mod_cmp)
        for e1, (t1, n1), e2, (t2, n2) in zip(s1.edges, s1.nodes, s2.edges, s2.nodes):
            if c := multi(e1, e2) or (t1 > t2) - (t1 < t2) or (t1 == 'M' and _wurcs_mod_cmp((n1[4], [0, 0]), (n2[4], [0, 0]))):
                return c
            if t1 == 'B':  # MonosaccharideComparator: longer backbone, lower score, larger SkeletonCode and anomeric symbol, more rings, more substituents at lower positions, then the modifications
                r1, r2 = residues[n1], residues[n2]
                if c := len(r2[0]) - len(r1[0]) or score(r1) - score(r2) or (r1[0] < r2[0]) - (r1[0] > r2[0]) or (r1[2] < r2[2]) - (r1[2] > r2[2]) or len(r2[3]) - len(r1[3]):
                    return c
                pairs = list(zip(sorted(((m, list(ps)) for ps, m in r1[3]), key = key), sorted(((m, list(ps)) for ps, m in r2[3]), key = key)))
                pairs += list(zip(sorted(((m, [p]) for p, m in r1[4]), key = key), sorted(((m, [p]) for p, m in r2[4]), key = key)))
                if c := next((c for a, b in pairs[:len(r1[3])] if (c := _wurcs_mod_cmp(a, b))), 0) or len(r2[4]) - len(r1[4]) or sum(p for p, _ in r1[4]) - sum(p for p, _ in r2[4]) or next(
                        (c for a, b in pairs[len(r1[3]):] if (c := _wurcs_mod_cmp(a, b))), 0):
                    return c
        return len(s2.edges) - len(s1.edges)

    def walk(seq, node):  # WURCSVisitorCollectSequence: residues ('B', node) and linkages ('M', (parent, acceptor, child, donor, MAP)) in traversal order, with the edge positions leading into each
        while True:
            seq.nodes.append(('B', node))
            seq.depth += 1
            if not (branches := kids.get(node, [])):
                seq.terminal += 1
                return
            if len(branches) == 1:
                acceptor, donor, child, mp = branches[0]
                seq.edges += [[acceptor], [[donor]]]
                seq.nodes.append(('M', (node, acceptor, child, donor, mp)))
                seq.depth, node = seq.depth + 1, child
                continue
            seq.branches += 1
            seq.points.append(seq.depth)
            subs = []
            for acceptor, donor, child, mp in branches:
                subs.append(SimpleNamespace(nodes = [('M', (node, acceptor, child, donor, mp))], edges = [[acceptor], [[donor]]], depth = 1, terminal = 0, branches = 0, points = []))
                walk(subs[-1], child)
            for sub in sorted(subs, key = cmp_to_key(seq_cmp)):
                seq.edges, seq.nodes, seq.points = seq.edges + sub.edges, seq.nodes + sub.nodes, seq.points + [p + seq.depth for p in sub.points]
                seq.branches, seq.terminal = seq.branches + sub.branches, seq.terminal + sub.terminal
            seq.depth += max(sub.depth for sub in subs)
            return

    same = lambda p: p
    kids = {parent: [(sorted(map(flipped.get(parent, same), acceptor)), flipped.get(child, same)(donor), child, mp) for acceptor, donor, child, mp in branches] for parent, branches in kids.items()}  # positions of renumbered alditols
    seq = SimpleNamespace(nodes = [], edges = [[]], depth = 0, terminal = 0, branches = 0, points = [])
    walk(seq, root)
    order = [n for t, n in seq.nodes if t == 'B']
    index = {node: i + 1 for i, node in enumerate(order)}
    ms = [_wurcs_ms(residues[node]) for node in order]
    unique = {u: i + 1 for i, u in enumerate(dict.fromkeys(ms))}
    lins = []
    for parent, acceptor, child, donor, mp in (n for t, n in seq.nodes if t == 'M'):  # LINComparator: fewer unknown positions, fewer alternatives, then residue by residue, then MAP
        glips = sorted([[(index[parent], p) for p in acceptor], [(index[child], donor)]], key = lambda g: (len(g), [(i, p == -1, p) for i, p in g]))
        lins.append(((sum(p == -1 for g in glips for _, p in g), sum(len(g) for g in glips if len(g) > 1), [(len(g), [(i, p == -1, p) for i, p in g]) for g in glips], mp != '', mp),
                     '-'.join('|'.join(f"{_wurcs_id(i)}{'?' if p == -1 else p}" for i, p in g) for g in glips) + mp))
    return (f"WURCS=2.0/{len(unique)},{len(order)},{len(lins)}/{''.join(f'[{u}]' for u in unique)}/" + '-'.join(str(unique[u]) for u in ms)
            + '/' + '_'.join(lin for _, lin in sorted(lins, key = lambda x: x[0])))


def oxford_to_iupac(oxford: str # Glycan in Oxford format
                    ) -> str: # Glycan in IUPAC-condensed format
    "Convert glycan from Oxford to IUPAC-condensed format"

    def parse_sialic_acid_bonds(glycan_string: str):
        "Extracts sialic acids and their linkages from the Oxford string"
        result = []
        pattern = r'(Sg?(?:)?)(\d*)((?:[\[\(][^\]\)]+[\]\)])*)?(\d*)'
        for match in re.finditer(pattern, glycan_string):
            residue = match.group(1)
            linkages = match.group(3) or ""
            count = int(match.group(4) or match.group(2) or 1)
            bonds = []
            for bracket in re.finditer(r'[\[\(]([^\]\)]+)[\]\)]', linkages):
                if len(bonds) >= count: break
                if 'Ac' in bracket.group(1):
                    residue = residue + 'Ac'
                    nums = [int(x.strip()) for x in str(bracket.group(1)).split(',') if x != 'Ac']
                else:
                    nums = [int(x.strip()) for x in bracket.group(1).split(',')]
                if 2 in nums:
                    for i, n in enumerate(nums):
                        if n == 2 and i + 1 < len(nums):
                            bonds.append(f"{nums[i+1]}")
                        elif i > 0 and nums[i-1] != 2 and i + 1 < len(nums) and nums[i + 1] == 2:
                            bonds.append(f"{n}")
                else:
                    bonds.extend(f"{n}" for n in nums if n in [3, 6, 8])
            out_res = _OXFORD_SIALIC_MAP[residue]
            bonds = bonds * count if len(bonds) == 1 else bonds + ["3/6"] * (count - len(bonds))  # S(6)2 is two a2-6 sialic acids, S(3,6)2 one of each
            for bond in bonds:
                result.append(f"{out_res}(a2-{bond})")
        return result

    def parse_galactose_info(sequence: str):
        "Extracts antennary galactose residues and their linkages from the Oxford string"
        pattern = r'(?<!S)G(?![a-z])(?:\(([^)]+)\))?(?:\[[^\]]+\])?(\d*)(?:\(([^)]+)\))?'
        match = re.search(pattern, sequence)
        if match:
            bond_str = match.group(1) or match.group(3)
            count = int(match.group(2)) if match.group(2) else 1
            if bond_str:
                bonds = [f'Gal(b1-{x.strip()})' for x in bond_str.split(',')]
                return bonds + [bonds[-1]] * (count - len(bonds))
            else:
                return ['Gal(b1-3/4)' for x in range(count)]
        else:
            return []

    def balance_mannose_branch_linkages(iupac: str, antenna_number: int | None = None):
        """
        Checks whether a1-3 and a1-6 branches are identical, if not assigns a1-3/6.
        If antenna_number is provided, assigns that number to the longest branch.
        Args:
            iupac: IUPAC string notation
            antenna_number: Optional preferred antenna number (3 or 6)
        """
        pattern = r'^(.*?)((?:\[[^\]]*\])?)(Man\(a1-3\))\[(.*?)(Man\(a1-6\))\]((?:\[[^\]]*\])*)(Man\(b1-4\))'  # every core branch (bisecting GlcNAc and Xyl) in group 6, not just the last
        match = re.search(pattern, iupac)
        if match:
            prefix = match.group(1)
            bracket_before_a1_3 = match.group(2)
            branch_a1_3_content = re.split(r'[\[\]]', prefix)[-1] + bracket_before_a1_3
            branch_a1_6_content = match.group(4)
            if branch_a1_3_content != branch_a1_6_content:
                if antenna_number is None:
                    iupac = prefix + bracket_before_a1_3 + 'Man(a1-3/6)' + '[' + match.group(4) + 'Man(a1-3/6)' + ']' + (match.group(6) or '') + match.group(7) + iupac[match.end():]
                elif antenna_number:
                    antenna_number = int(antenna_number)
                    long_num, short_num = (6, 3) if (len(branch_a1_3_content) >= len(branch_a1_6_content)) ^ (antenna_number == 3) else (3, 6)
                    iupac = prefix + bracket_before_a1_3 + f'Man(a1-{long_num})' + '[' + match.group(4) + f'Man(a1-{short_num})' + ']' + (match.group(6) or '') + match.group(7) + iupac[match.end():]
        return iupac

    match = re.fullmatch(r'^(?:M|Man)[-]?(\d+)(?:GlcNAc2)?$', oxford, re.IGNORECASE)
    if match:
        oxford = f'M{match.group(1)}'
    oxford = oxford.replace("(s)", "Sulf")
    oxford = oxford.strip().split('/')[0]
    antennae = {}
    iupac = "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    if oxford in _OXFORD_HARDCODED:
        return _OXFORD_HARDCODED[oxford]
    oxford = oxford.replace("[SO4-2]", "Sulf")
    if "Sulf" in oxford:
        sulf = oxford[oxford.index("Sulf") + 4:oxford.index("Sulf") + 5]
        sulf = int(sulf) if sulf.isdigit() else 1
        oxford = re.sub(r'Sulf\d?', '', oxford)  # the sulfate count goes too, or A2G2(s)2 would read as 22 Gal
    else:
        sulf = 0
    if 'B' in oxford:
        split = iupac.index(']')
        iupac = iupac[:split + 1] + "[GlcNAc(b1-4)]" + iupac[split + 1:]
    if 'X' in oxford:  # bisecting GlcNAc (b1-4) and xylose (b1-2) sit on different positions of the core Man, so one does not exclude the other
        split = iupac.index(']')
        iupac = iupac[:split + 1] + "[Xyl(b1-2)]" + iupac[split + 1:]
    if oxford.startswith('F'):
        split = iupac.rindex(')')
        fuc = "[Fuc(a1-3)]" if oxford.startswith('F(3)') or ("X" in oxford and not oxford.startswith(
            'F(6)')) else "[Fuc(a1-6)]"  # F(3) states the plant/insect core a1-3 fucose, which X implies
        iupac = iupac[:split + 1] + fuc + iupac[split + 1:]
    if 'F' in oxford[1:]:
        nth = oxford.count('F')
        rest = oxford[find_nth(oxford, "F", nth) + 1:]
        antennae["F"] = int(rest[0]) if rest[:1].isdigit() else 1
    floaty = ''
    is_hybrid = False
    if 'M' in oxford:
        M_count = int(oxford[oxford.index("M") + 1]) - 3
        if M_count > 0 and re.search(r'A\d', oxford):  # Oxford only writes M for high-mannose and hybrid glycans, so an antenna makes it a hybrid, sialylated or not
            is_hybrid = True
            if M_count == 1:
                iupac = iupac.replace("Man(a1-6)]", "Man(a1-3/6)Man(a1-6)]")
            elif M_count == 2:
                iupac = iupac.replace("Man(a1-6)]", "Man(a1-3)[Man(a1-6)]Man(a1-6)]")
            else:
                iupac = iupac.replace("Man(a1-6)]", "Man(a1-3)[Man(a1-6)]Man(a1-6)]")
                for _ in range(M_count - 2):
                    floaty += "{Man(a1-2/3/6)}"
        else:
            for _ in range(M_count):
                floaty += "{Man(a1-2/3/6)}"
    oxford_wo_branches = bracket_removal(oxford)
    branches = {"A": int(oxford_wo_branches[oxford_wo_branches.index("A") + 1]) if "A" in oxford_wo_branches and oxford_wo_branches[oxford_wo_branches.index("A") + 1] != "c" else 0}
    extras = {"Ga": int(oxford_wo_branches[oxford_wo_branches.index("Ga") + 2]) if "Ga" in oxford_wo_branches and oxford_wo_branches[oxford_wo_branches.index("Ga") + 2].isdigit() else 0,
              "Gal": int(oxford_wo_branches[oxford_wo_branches.index("Gal") + 3]) if "Gal" in oxford_wo_branches and oxford_wo_branches[oxford_wo_branches.index("Gal") + 3].isdigit() else 0,
              "Lac": int(oxford_wo_branches[oxford_wo_branches.index("Lac") + 3]) if "Lac" in oxford_wo_branches and oxford_wo_branches[oxford_wo_branches.index("Lac") + 3] != "D" else 0,
              "LacDiNAc": 1 if "LacDiN" in oxford_wo_branches else 0,
              "GalNAc": int(oxford_wo_branches[oxford_wo_branches.index("GalNAc") + 6]) if "GalNAc" in oxford_wo_branches and oxford_wo_branches[oxford_wo_branches.index("GalNAc") + 6:][:1].isdigit() else 0}
    branches['G'] = parse_galactose_info(oxford)
    branches['S'] = parse_sialic_acid_bonds(oxford)
    branches['A'] = ['GlcNAc(b1-?)' for x in range(branches['A'])]
    built_branches = []
    while sum([len(x) for x in branches.values()]) > 0:
        temp = ''
        for c in ["S", "G", "A"]:
            if len(branches[c]) > 0:
                temp += branches[c].pop(0)
        if temp:
            built_branches.append(temp)
    i = 0
    for b in built_branches:
        if i == 0:
            iupac = b + iupac
        elif i == 1:
            split = iupac.index("[Man")
            iupac = iupac[:split + 1] + b + iupac[split + 1:]
        elif i == 2:
            split = iupac.index("Man")
            iupac = iupac[:split] + "[" + b + "]" + iupac[split:]
        elif i == 3:
            split = find_nth(iupac, "Man", 2)
            iupac = iupac[:split] + "[" + b + "]" + iupac[split:]
        i += 1
    for e, v in extras.items():
        while v > 0:
            if iupac.startswith("Gal(b"):
                iupac = _OXFORD_MAPPING[e] + iupac
            elif "[Gal(b" in iupac:
                split = iupac.index("[Gal(b")
                iupac = iupac[:split + 1] + _OXFORD_MAPPING[e] + iupac[split + 1:]
            else:
                iupac = _OXFORD_MAPPING[e] + iupac
            v -= 1
    if antennae:
        for k, v in antennae.items():
            while v > 0:
                if "Gal(b1-3/4)Glc" in iupac:
                    split = iupac.index("Gal(b1-3/4)Glc")
                    iupac = iupac[:split + len("Gal(b1-3/4)")] + "[" + _OXFORD_MAPPING[k] + "]" + iupac[split + len("Gal(b1-3/4)"):]
                else:
                    if "GalNAc(b1-4)Glc" not in iupac:
                        raise ValueError(
                            f"'{oxford}' was routed to Oxford nomenclature but has no N-glycan core; if this is a composition (e.g., 'H4N4F1S1'), use canonicalize_composition instead.")
                    split = iupac.index("GalNAc(b1-4)Glc")
                    iupac = iupac[:split + len("GalNAc(b1-4)")] + "[" + _OXFORD_MAPPING[k] + "]" + iupac[split + len("GalNAc(b1-4)"):]
                v -= 1
    iupac = iupac.replace("GlcNAc(b1-?)[Neu5Ac(a2-3/6)]Man", "[Neu5Ac(a2-3/6)]GlcNAc(b1-?)Man")
    while "Neu5Ac(a2-8)G" in iupac:
        candidate = iupac.replace("Neu5Ac(a2-8)G", "G", 1)
        if not (hit := re.search(r'(?<!8\))Neu5Ac\(a2-[36?](?:/[36?])*\)', candidate)):
            break
        iupac = candidate[:hit.start()] + "Neu5Ac(a2-8)" + candidate[hit.start():]
    while "[Neu5Ac(a2-8)]" in iupac:
        candidate = iupac.replace("[Neu5Ac(a2-8)]", "", 1)
        if not (hit := re.search(r'(?<!8\))Neu5Ac\(a2-[36?](?:/[36?])*\)', candidate)):
            break
        iupac = candidate[:hit.start()] + "Neu5Ac(a2-8)" + candidate[hit.start():]
    while sulf > 0:
        iupac = iupac.replace("Gal(", "GalOS(", 1)
        sulf -= 1
    iupac = iupac.replace("GlcNAc(b1-?)Man", "GlcNAc(b1-2)Man")
    antenna_number = match.group(2) if (match := re.search(r'A\d+(B)?\[([36])\]', oxford)) else None
    if not is_hybrid:
        iupac = balance_mannose_branch_linkages(iupac, antenna_number = antenna_number)
    return floaty + iupac.strip('[]')


def glycan_to_oxford(glycan: str # N-glycan in IUPAC-condensed format
                     ) -> str: # N-glycan in Oxford nomenclature, e.g., FA2G2S(6)2
    "Convert N-glycan from IUPAC-condensed to Oxford nomenclature (core fucose, antennae, bisecting GlcNAc, galactoses, sialic acids), which keeps the residue counts but not every linkage or arm"
    from glycowork.motif.graph import glycan_to_nxGraph, subgraph_isomorphism
    from glycowork.motif.tokenization import glycan_to_composition
    if get_class(glycan) != 'N':
        raise ValueError(f"'{glycan}' is no N-glycan with a chitobiose core, which Oxford nomenclature presupposes.")
    res = Counter(label for _, label in glycan_to_nxGraph(glycan).nodes(data = 'string_labels') if not re.fullmatch(r'[ab?]?[\d?]-[\d?/]+', label))
    if other := set(res) - {'Man', 'GlcNAc', 'Gal', 'Fuc', 'Xyl', 'Neu5Ac', 'Neu5Gc'}:
        raise ValueError(f"'{glycan}' contains {sorted(other)}, which Oxford nomenclature has no letter for.")
    core_fuc = re.findall(r'\[Fuc\(a1-([\d?/]+)\)\](?=(?:\[[^\[\]]*\])*GlcNAc$)', glycan)  # branches on the reducing-end GlcNAc
    bisect, xyl = subgraph_isomorphism(glycan, 'GlcNAc(b1-4)Man(b1-4)GlcNAc(b1-4)GlcNAc'), subgraph_isomorphism(glycan, 'Xyl(b1-2)Man(b1-4)GlcNAc')
    antennae = subgraph_isomorphism(glycan, 'GlcNAc(b1-?)Man(a1-?)Man(b1-4)GlcNAc', count = True)
    galpha = subgraph_isomorphism(glycan, 'Gal(a1-?)Gal', count = True)
    if len(core_fuc) > 1 or (antennae and res['Man'] < 3) or subgraph_isomorphism(glycan, 'Fuc(a1-?)Gal'):
        raise ValueError(f"'{glycan}' has a feature (difucosylated core, truncated core with antennae, or Fuc on Gal) that Oxford nomenclature cannot write.")

    def sialic(residue: str, code: str) -> str:
        "Writes the sialic acid count, with linkages when all are known: S(6)2 for two a2-6, S(3,6)2 for one each"
        links = sorted(re.findall(rf'{residue}\(a2-([\d?/]+)\)', glycan))
        if not res[residue]:
            return ''
        if not all(k in ('3', '6', '8') for k in links):
            return f"{code}{res[residue]}"
        return f"{code}({','.join(links if len(set(links)) > 1 else links[:1])}){len(links)}"

    oxford = ('F(3)' if core_fuc == ['3'] else 'F' if core_fuc else '') + ('X' if xyl else '') + (f"M{res['Man']}" if res['Man'] > 3 or not antennae else '')
    oxford += (f"A{antennae}" if antennae else '') + ('B' if bisect else '') + (f"F{res['Fuc'] - len(core_fuc)}" if res['Fuc'] > len(core_fuc) else '')
    oxford += (f"G{res['Gal'] - galpha}" if res['Gal'] > galpha else '') + (f"Ga{galpha}" if galpha else '') + sialic('Neu5Ac', 'S') + sialic('Neu5Gc', 'Sg')
    # Oxford names count residues on a fixed core, so anything they cannot place (LacNAc repeats, a Fuc on an antenna without Gal, fewer than three Man) shows up as a different composition, or no reading at all, when read back
    try:
        readable = glycan_to_composition(oxford_to_iupac(oxford)) == glycan_to_composition(glycan)
    except ValueError:
        readable = False
    if not readable:
        raise ValueError(f"'{glycan}' has residues that Oxford nomenclature cannot place (e.g., LacNAc repeats or a truncated core); '{oxford}' would describe a different glycan.")
    return oxford


def glycam_to_iupac(glycan: str # Glycan in GLYCAM nomenclature
                    ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from GLYCAM to IUPAC-condensed format"
    # Convert single D/L to D-/L- format instead of stripping
    pattern = r'(?:^([DL])(?!Dman)|(?<=[\d?])([DL])(?!Dman)|(?<=[\[\]])([DL])(?!Dman))|(?:\[(\d+[SPCMeAc\d]+)\])'
    glycan = re.sub(r'(?:[abx?](\d))?-OME$', lambda m: f"[{m.group(1) or '1'}Me]", glycan)  # a methyl glycoside on the anomeric carbon, C2 of a ketose (DNeup5Acb2-OME is Neu2Me5Ac)
    glycan = re.sub(r'(?:[abx?]\d)?-OH$', '', glycan)  # DGlcpNAcb1-OH and GlcNAc-OH both end in GlcNAc
    glycan = re.sub(pattern, lambda m: re.sub(r'(\d)A(?!c)', r'\1Ac', m.group(4)) if m.group(4) else f"{m.group(1) or m.group(2) or m.group(3)}-", glycan.replace(',', ''))  # a modification stays as it is (older sequences write acetyl as A), a lone D or L becomes D- or L-
    glycan = re.sub(r'(?:^|(?<=[-\d\[\]]))([A-Z][a-z]{2}|KDN)p', r'\1', glycan)  # the pyranose p after every stem, also of ketoses (Frup) that canonicalize_iupac has no Frup entry for
    glycan = re.sub(r'(?<=Neu)(?:\d+(?:Ac|Gc|Me|S|P))+', lambda m: ''.join(sorted(re.findall(r'\d+(?:Ac|Gc|Me|S|P)', m.group()), key = lambda x: int(re.match(r'\d+', x).group()))), glycan)  # GLYCAM writes derivatives after the N-acyl (DNeup5Ac[4Me]), IUPAC in positional order (Neu4Me5Ac)
    return re.sub(r'([abx?])(\d)-(\d+|\?)', r'(\1\2-\3)', glycan).replace('DmanpHep', 'DManpHep')  # linkages in parentheses, as GLYCAM never parenthesizes, so a two-digit acceptor (Neu5Gc(a2-11)) stays whole; capitalized here, before a branched heptose is mistaken for a modification


def _configured_residues(glycan: str, # Glycan in IUPAC-condensed format
                         nomenclature: str # Name of the target nomenclature, for error messages
                         ) -> Generator[str | tuple[str, str, str, str, tuple[str, str, str] | None], None, None]: # '[' or ']', or (D/L, stem, p/f, substituents, (anomer, donor carbon, acceptor position) or None at the reducing end)
    "Walks an IUPAC-condensed glycan in written order, splitting each monosaccharide into absolute configuration, stem, ring form, and substituents, for nomenclatures that state configuration and ring size"
    from glycowork.motif.smiles import ENANTIOMER  # smiles.py is built on graph.py, which imports this module
    if '{' in glycan or glycan.startswith('['):
        raise ValueError(f"'{glycan}' has floating parts or is a repeating unit, which {nomenclature} cannot write.")
    stems = '|'.join(sorted((k for k in ENANTIOMER if len(k) <= 3), key = len, reverse = True))  # trivial names (Glc, Neu, Kdo); deoxy and heptose names state their configuration differently
    for m in re.finditer(r'\[|\]|([^\[\]()]+)(?:\(([ab?]?)([\d?])-([\d?/]+)\))?', glycan):
        if not m.group(1):
            yield m.group()
            continue
        if not (r := re.fullmatch(rf'(?:([DL])-)?({stems})(f?)([^-]*(?:-ol)?)', m.group(1))):
            raise ValueError(f"'{m.group(1)}' in '{glycan}' is not a monosaccharide with a trivial name and known configuration, which {nomenclature} needs.")
        dl, stem, ring, rest = r.groups()
        yield (dl or ENANTIOMER.get(stem + ring, ENANTIOMER[stem]), stem, ring or 'p', rest, m.group(4) and m.group(2, 3, 4))


def glycan_to_glycam(glycan: str, # Glycan in IUPAC-condensed format, with every linkage defined
                     reducing_anomer: str = 'b' # Anomer of the reducing-end residue ('a' or 'b'), which IUPAC-condensed leaves open but GLYCAM needs to build a structure; e.g., 'a' for mucin-type O-glycans
                     ) -> str: # Glycan in GLYCAM condensed nomenclature, e.g., DGalpb1-4DGlcpNAcb1-OH
    "Convert glycan from IUPAC-condensed to GLYCAM condensed nomenclature, e.g., as input for the GLYCAM-Web carbohydrate builder"
    if reducing_anomer not in ('a', 'b'):
        raise ValueError(f"reducing_anomer has to be 'a' or 'b', not {reducing_anomer!r}.")
    out = []
    for token in _configured_residues(glycan, 'GLYCAM'):
        if isinstance(token, str):
            out.append(token)
            continue
        dl, stem, ring, rest, link = token
        if stem == 'Neu' and (n5 := re.search(r'5[AG]c', rest)):  # GLYCAM writes Neu5Ac as DNeup5Ac and only further substituents as derivatives
            suffix, rest = n5.group(), rest[:n5.start()] + rest[n5.end():]
        else:
            suffix, rest = re.match(r'(NAc|NS|N|A|)(.*)', rest).groups()
        c1 = 2 if stem in ('Neu', 'Kdn', 'Fru', 'Psi', 'Sor', 'Tag') else 1
        aglycone = 'OME' if link is None and re.search(rf'(?<!\d){c1}Me', rest) else 'OH'  # a methyl glycoside sits on the anomeric carbon; Neu1Me5Ac is a methyl ester
        rest = re.sub(rf'(?<!\d){c1}Me', '', rest, count = 1) if aglycone == 'OME' else rest
        defined = link is None or (link[0] in ('a', 'b') and (link[1] + link[2]).isdigit())
        buildable = stem in ('Glc', 'Gal', 'Man', 'All', 'Alt', 'Gul', 'Ido', 'Tal', 'Fuc', 'Qui', 'Rha', 'Ara', 'Lyx', 'Rib', 'Xyl', 'Fru', 'Psi', 'Sor', 'Tag', 'Neu', 'Kdn')
        if not (defined and buildable and re.fullmatch(r'(?:\d(?:Ac|Me|S))*', rest)):
            raise ValueError(f"'{glycan}' cannot be written in GLYCAM nomenclature, which needs every linkage defined and only builds common monosaccharides with acetyl, methyl and sulfate derivatives.")
        mods = re.findall(r'\d(?:Ac|Me|S)', rest)
        out.append(f"{dl}{'KDN' if stem == 'Kdn' else stem}{ring}{suffix}{'[' + ','.join(mods) + ']' if mods else ''}"
                   + (f"{link[0]}{link[1]}-{link[2]}" if link else f"{reducing_anomer}{c1}-{aglycone}"))
    return ''.join(out)


def glycan_to_iupac_extended(glycan: str # Glycan in IUPAC-condensed format
                             ) -> str: # Glycan in IUPAC-extended format as GlyTouCan writes it, e.g., β-D-Galp-(1→4)-?-D-GlcpNAc-(1→
    "Convert glycan from IUPAC-condensed to IUPAC-extended format, which states anomer, absolute configuration, and ring size of every monosaccharide"
    out = []
    for token in _configured_residues(glycan, 'IUPAC-extended'):
        if isinstance(token, str):
            out.append(token)
            continue
        dl, stem, ring, rest, link = token
        if rest.endswith('-ol'):  # an alditol is open-chain, so it has neither ring size nor anomer
            out.append(f"{dl}-{stem}{rest}" + (f"-({link[1]}→{link[2]})-" if link else ''))
        elif link:
            out.append(f"{ {'a': 'α', 'b': 'β'}.get(link[0], '?')}-{dl}-{stem}{ring}{rest}-({link[1]}→{link[2]})-")
        else:
            # The reducing end has no stated anomer; a free anomeric carbon is left open towards the aglycone, as in GlyTouCan, while an aglycone such as in Glc1Cer closes it
            anomeric = '2' if stem in ('Neu', 'Kdn', 'Kdo', 'Ko', 'Pse', 'Leg', 'Aci', 'Dha', 'Fru', 'Psi', 'Sor', 'Tag', 'Sed') else '1'
            out.append(f"?-{dl}-{stem}{ring}{rest}" + ('' if re.search(rf'(?<![\d,]){anomeric}[A-Z]', rest) else f"-({anomeric}→"))
    return ''.join(out).replace('-]', ']-')


def glycoworkbench_to_iupac(glycan: str # Glycan in GlycoWorkBench nomenclature
                            ) -> str: # Basic IUPAC-condensed format
    """Convert GlycoWorkBench nomenclature to IUPAC-condensed format."""
    glycan = glycan.replace("--?[", '').replace('/#lcleavage', '').split('$')[0]  # a labile loss counts for the whole glycan, as in read_glycomics
    if '/#' in glycan:
        raise ValueError(f"'{glycan}' is a GlycoWorkbench fragment (it carries a cleavage marker), not a glycan.")
    while match := re.search(r'--(\d+)\[(.*?)\](?:_\d+)?(?:\^\d+)?', glycan):
        glycan = glycan[:match.start()] + match.group(2) * int(match.group(1)) + glycan[match.end():]
    main, _, floaty = re.sub(r'--\?\](?:_\d+)?(?:\^\d+)?|--\?(?=--|\)|$)', '', glycan).partition('}')  # the end of a repeat, and the link onto it that each copy ends with

    def parse(text):  # a residue and its children, of which n are written as n - 1 opening parentheses and the children separated by closing ones, ((--c1)--c2)--c3, as GWSParser.readSubtree reads them
        token = re.match(r'(?:[^-(),]|-(?!-)|,(?=[pfo?](?:[@(-]|$)))*', text).group()
        rest = text[len(token):]
        opening = len(rest) - len(rest.lstrip('('))
        rest, kids, depth = rest[opening:], [], 0
        while rest:
            if opening:
                end = next((i for i, c in enumerate(rest) if (depth := depth + (c == '(') - (c == ')')) < 0), len(rest))
                child, rest, depth, opening = rest[:end], rest[end + 1:], 0, opening - 1
            else:
                child, rest = rest, ''
            if child:
                kids.append(parse(child[2:]))
        return token, kids

    def label(node, root = False):  # glycowork name of a residue with its substituent children, its anomer and anomeric carbon, and its other children
        if not (hit := _GWB_RESIDUE.fullmatch(node[0])):
            return node[0], '?', '1', node[1]
        _, anomer, config, name, ring = hit.groups()
        anomer, carbon = (anomer or '??')[0].replace('o', '?'), (anomer or '??')[1]
        carbon = carbon if carbon.isdigit() else '2' if name in ('Neu', 'NeuAc', 'NeuGc', 'KDN', 'KDO', 'Ko', 'Fru') else '1'  # an unknown anomeric carbon (b?D-GalA) is the residue's own
        subs, kids = [], []
        for kid in node[1]:
            sub = _GWB_RESIDUE.fullmatch(kid[0])
            if sub and not kid[1] and (sub.group(4) in _GWB_GROUPS or sub.group(4) == 'NAc' and sub.group(1).isdigit()):
                subs.append(('?' if '/' in sub.group(1) else sub.group(1), sub.group(4)))  # a sulfate at 3 or 4 is one at an unknown position, GalNAcOS
            else:
                kids.append(kid)
        suffix = '-ol' if root and ring == 'o' else ''
        if name in _GWB_WHOLE:  # their own name, then the substituents by position
            mods = sorted((('O' if p == '?' else p) + _GWB_GROUPS.get(g, g) for p, g in subs), key = lambda m: (not m[0].isdigit(), m.zfill(4)))
            return _GWB_WHOLE[name] + ''.join(mods) + suffix, anomer, carbon, kids
        if name not in _GWB_NAMES:  # a residue glycowork has no name for, as written
            return f"{config + '-' if config else ''}{name}{''.join(('O' if p == '?' else p) + _GWB_GROUPS.get(g, g) for p, g in subs)}{suffix}", anomer, carbon, kids
        stem, amines, uronic, acyls = _GWB_NAMES[name]
        amines, acyls, own = {2} if amines else set(), list(acyls), {'Neu': 5, 'Mur': 2}.get(stem)
        for p, g in subs:
            if g == 'NAc':  # an acetylated amino group (Fuc,p--2?1NAc is FucNAc, Neu,p--5?1NAc Neu5Ac)
                amines |= set() if int(p) == own else {int(p)}
                acyls.append((p, 'Ac'))
            elif p == 'N':  # on the amino group (GlcN,p--N?1S, All,p--N?1Ac)
                amines |= set() if own else {2}
                acyls.append((str(own or 2), _GWB_GROUPS[g]))
            else:
                acyls.append((p, _GWB_GROUPS[g]))
        cfg = 'X' if stem in ('Neu', 'Kdn', 'Kdo', 'Ko') else config or '?'
        token = f"?{cfg}{stem}{'f' if ring == 'f' else 'p'}{''.join('N' if a == 2 else f'{a}N' for a in sorted(amines, key = lambda a: (a != 2, a)))}{uronic}{suffix}"
        name = _csdb_label(token, acyls)[0]
        return name.replace('N2S', 'NS', 1) if ('N', 'S') in subs else name, anomer, carbon, kids  # an N-sulfate on the amino group is GlcNS, one at C2 GlcN2S, as glycowork keeps both

    def render(node, root = False):  # the subtree and its linkage onto the parent
        name, anomer, carbon, kids = label(node, root)
        branches = sorted(('{}({})'.format(*render(k)) for k in kids), key = lambda b: (-b.count('('), b))
        pos = hit.group(1).replace('N', '?') if (hit := _GWB_RESIDUE.fullmatch(node[0])) else '?'
        return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + name, f"{anomer}{carbon}-{pos}"

    reducing_end = parse(main)
    if not reducing_end[1]:
        return glycan
    body, _ = render(reducing_end[1][0], root = True)
    floating = ''
    for kid in parse('}' + floaty)[1] if floaty else []:
        hit = _GWB_RESIDUE.fullmatch(kid[0])
        floating += '{{{}}}'.format(('O' if hit.group(1) == '?' else hit.group(1)) + _GWB_GROUPS[hit.group(4)]) if hit and not kid[1] and hit.group(4) in _GWB_GROUPS else '{{{}({})}}'.format(*render(kid))  # a floating sulfate or phosphate is a substituent, {OS}, not a residue
    return floating + body


def glycan_to_glycoworkbench(glycan: str # Glycan in IUPAC-condensed format
                             ) -> str: # Glycan in GlycoWorkbench's sequence format (.gws), e.g., freeEnd--??1D-GlcNAc,p--4b1D-Gal,p$MONO,Und,0,0,freeEnd
    "Convert glycan from IUPAC-condensed to the sequence format of GlycoWorkbench and GlycanBuilder, in the order of GlycoWorkbench's own canonical writer, e.g., to annotate spectra or build structure databases in GlycoWorkbench"
    from glycowork.motif.graph import _glycan_graph
    if glycan.startswith('[') or '^' in glycan or '|' in glycan:
        raise ValueError(f"'{glycan}' is a repeating unit or has anchored floating parts, which GlycoWorkbench's format cannot write.")
    _, _, pattern = _csdb_stems()
    reduced = glycan.endswith('-ol')

    def residue(label: str, linked: set[str], root: bool) -> tuple[str, list[tuple[str, str]], str]:
        "GlycoWorkbench residue (configuration, name, ring), the substituents it writes as its children as (position, name), and its anomeric carbon"
        label = re.sub(r'(?<=[a-z])((?:O(?:S|P|Me|Ac))+)N(?=$|\d|O|-)', r'N\1', label)  # lib's GlcOSN is GlcNOS
        try:
            name, subs, open_chain, stem, _ = _csdb_residue(label, glycan)
        except ValueError:
            raise ValueError(f"'{label}' in '{glycan}' is not a residue GlycoWorkbench can write.") from None
        _, cfg, anh, stem, ring, en, amines, uronic, halo, suffix = pattern.fullmatch('?' + name).groups()
        amines, own = {2 if a == 'N' else int(a[:-1]) for a in re.findall(r'\d*N', amines)}, {'Neu': 5, 'Mur': 2}.get(stem)
        acyl = [(int(p), g) for p, g in subs if p.isdigit() and int(p) in amines | {own}]
        subs, acyl_at = [s for s in subs if not (s[0].isdigit() and int(s[0]) in amines | {own})], dict(acyl)
        if len(acyl_at) < len(acyl) or anh or halo or open_chain and not (root and suffix == '-ol'):  # N-acyl-N-methyl amines (GlcNMeOCm), anhydro and halogeno sugars, and open chains other than the reduced end
            raise ValueError(f"'{label}' in '{glycan}' is not a residue GlycoWorkbench can write.")
        if re.match(r'(?:D-)?Bac', label):  # bacillosamine (2,4-diamino-2,4,6-trideoxy-D-glucose), free or with both amino groups acetylated
            base, done = {(): 'Bac', ('Ac', 'Ac'): 'BacNAc'}.get(tuple(g for _, g in sorted(acyl))), {2, 4}
        elif en:
            base, done = '4uHexA' if (stem, en, uronic, cfg) == ('4dthrHex', '4en', 'A', 'L') else None, set()
        elif own:
            base, done = {('Neu', None): 'Neu', ('Neu', 'Ac'): 'NeuAc', ('Neu', 'Gc'): 'NeuGc', ('Mur', 'Ac'): 'MurNAc'}.get((stem, acyl_at.get(own))), {own}
        else:
            base, done = _GWB_STEMS.get(stem + uronic), set()
            if 2 in amines and not uronic and stem in ('Glc', 'Gal', 'Man', 'Hex'):  # GlcNAc, GalN, HexNAc, with any other group on the amino group (GlcNS) as a child
                base, done = base + ('NAc' if acyl_at.get(2) == 'Ac' else 'N'), {2}
                subs = subs if acyl_at.get(2) in (None, 'Ac') else [('2' if f"N2{acyl_at[2]}" in label else 'N', acyl_at[2])] + subs
        if base is None:
            raise ValueError(f"'{label}' in '{glycan}' is not a residue GlycoWorkbench can write.")
        for a in sorted(amines - done):
            if acyl_at.get(a) != 'Ac':  # GlycoWorkbench holds an amino group only acetylated, as its NAc substituent
                raise ValueError(f"'{label}' in '{glycan}' has an amino group GlycoWorkbench cannot write.")
            subs.append((str(a), 'NAc'))
        groups, out = {v: k for k, v in _GWB_GROUPS.items()} | {'NAc': 'NAc'}, []
        for p, g in subs:
            if g not in groups or len(p) > 1 or p in linked:  # a position is one character; a phosphate on a linked position is a phosphodiester (GlcNAc1P(a1-6)Man), which GlycoWorkbench cannot write
                raise ValueError(f"'{label}' in '{glycan}' has a substituent ('{p}{g}') GlycoWorkbench cannot write.")
            out.append((p, groups[g]))
        chirality = '' if cfg == '?' or base == '4uHexA' else 'D-' if cfg == 'X' else f"{cfg}-"  # Neu, Kdo, Kdn, and Ko are D; a superclass only as glycowork states it (D-HexA)
        ring = 'o' if suffix else ring or ('' if base == 'Hept' else 'p')  # residue_types gives every residue a ring size but the heptoses
        return f"{chirality}{base}{',' + ring if ring else ''}", out, '2' if stem in _CSDB_KETOSES else '1'

    def subtree(graph, node: int, donor: str | None) -> tuple[str, str]:
        "A residue with its children (GWSParser.writeSubtree, in the lexical order of its writeGlycanOrdered), and its anomeric carbon"
        kids = []
        for linkage in graph.succ[node]:
            if not (link := re.fullmatch(r'([ab?]?)([\d?])-([\d?](?:/[\d?])*)', graph.nodes[linkage]['string_labels'])) or not graph.succ[linkage]:
                raise ValueError(f"'{graph.nodes[linkage]['string_labels']}' in '{glycan}' is not a linkage GlycoWorkbench can write.")
            kids.append((*link.groups(), graph.succ[linkage][0]))
        linked = {acc for _, _, acc, _ in kids if acc.isdigit()} | ({donor} if donor else set())  # a substituent there would be a phosphodiester or a clash
        name, subs, carbon = residue(graph.nodes[node]['string_labels'], linked, donor is None)
        children = sorted([f"--{p}?1{g}" for p, g in subs] + [f"--{acc}{anomer or '?'}{d}{subtree(graph, child, d)[0]}" for anomer, d, acc, child in kids])
        return name + '(' * (len(children) - 1) + ')'.join(children), carbon

    graph = _glycan_graph(re.sub(r'\{[^{}]*\}', '', glycan))
    body, carbon = subtree(graph, max(graph.nodes), None)
    parts = []
    for bit in re.findall(r'\{([^{}]*)\}', glycan):  # floating parts, under GlycoWorkbench's bracket
        if not (m := re.fullmatch(r'(.*)\(([ab?]?)([\d?])-([\d?](?:/[\d?])*)\)', bit)):
            raise ValueError(f"'{{{bit}}}' in '{glycan}' is a floating part GlycoWorkbench cannot write.")
        part = _glycan_graph(m.group(1))
        parts.append(f"--{m.group(4)}{m.group(2) or '?'}{m.group(3)}{subtree(part, max(part.nodes), m.group(3))[0]}")
    end = 'redEnd' if reduced else 'freeEnd'
    return f"{end}--??{carbon}{body}{'}' + '(' * (len(parts) - 1) + ')'.join(sorted(parts)) if parts else ''}$MONO,Und,0,0,{end}"


def pglyco_to_iupac(glycan: str # Glycan in pGlyco nested-tree nomenclature
                    ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from pGlyco/pGlycoQuant nested-tree nomenclature, such as (N(F)(N(H(H(N(H)))(H(N(H(A))))))), to barebones IUPAC-condensed format, inferring monosaccharides and linkages from their position in the N-glycan"
    if not _PGLYCO_TREE.fullmatch(glycan) or glycan.count('(') != glycan.count(')') or re.search(r'\((?=[^HNAGF])', glycan):
        raise ValueError(f"'{glycan}' is not a well-formed pGlyco tree; expected one balanced expression over the tokens H, N, A, G, and F, such as '(N(N(H)))'")
    idx = [0]

    def parse():  # each node is written as (X child1 child2 ...), starting from the reducing end
        token, kids, idx[0] = glycan[idx[0]+1], [], idx[0]+2
        while glycan[idx[0]] == '(':
            kids.append(parse())
        idx[0] += 1
        return token, kids

    def render(node, mono, ctx):  # identity and linkage of a node are decided by its parent's position in the glycan
        branches, seen = [], []
        for kid in sorted(node[1], key = lambda k: (-len(k[1]), k[0])):
            kid_mono, link, kid_ctx = _PGLYCO_RULES.get((ctx, kid[0]), (_PGLYCO_MONO[kid[0]], f"?{'2' if kid[0] in 'AG' else '1'}-?", 'end'))
            link = _PGLYCO_REPEAT.get((ctx, kid[0]), link) if kid[0] in seen else link
            seen.append(kid[0])
            branches.append(f"{render(kid, kid_mono, kid_ctx)}({link})")
        branches.sort(key = lambda b: (-b.count('('), b))
        return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + mono

    root = parse()
    if idx[0] != len(glycan):
        raise ValueError(f"'{glycan}' holds more than one pGlyco tree; only the leading '{glycan[:idx[0]]}' would be read, so the rest is silently lost")
    return render(root, 'GlcNAc' if root[0] == 'N' else _PGLYCO_MONO[root[0]], 'core0' if root[0] == 'N' else 'end')


def strucgp_to_iupac(glycan: str # Glycan in StrucGP structure coding, such as A2B2C1D1E2F1fedD1E2edcbB5ba
                     ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from StrucGP structure coding to barebones IUPAC-condensed format, inferring monosaccharides and linkages from their position in the N-glycan as pglyco_to_iupac does, and the Man(a1-3)/Man(a1-6) arms and their branches from StrucGP's child order"
    nodes, stack = [], []
    for t in re.findall(r'[A-Z][1-5]|[a-z]', glycan) if _STRUCGP_CODE.fullmatch(glycan) else ['?']:
        if t[0].isupper() and ord(t[0]) - 65 == len(stack) and (stack or not nodes):
            nodes.append((_STRUCGP_TOKEN[t[1]], []))
            if stack:
                nodes[stack[-1]][1].append(nodes[-1])
            stack.append(len(nodes) - 1)
        elif t.islower() and stack and ord(t) - 97 == len(stack) - 1:
            stack.pop()
        else:
            stack = None
            break
    if stack != []:
        raise ValueError(f"'{glycan}' is not a well-formed StrucGP structure code; expected one tree in which each uppercase letter (depth) with a digit 1-5 is closed by its lowercase letter, such as 'A2B2C1cba'")

    def render(node, mono, ctx):  # StrucGP lists children in a fixed order: the first Man on the core Man is the a1-3 arm, the second the a1-6 arm (716 of 716 hybrids in published StrucGP tables carry their GlcNAc on the first arm), and so on down the arms
        branches, seen = [], {}
        for kid in node[1]:
            i = seen[kid[0]] = seen.get(kid[0], -1) + 1
            pair = sum(k[0] == kid[0] for k in node[1]) == 2
            kid_mono, link, kid_ctx = _PGLYCO_RULES.get(('arm' if ctx.startswith('arm') else ctx, kid[0]), (_PGLYCO_MONO[kid[0]], f"?{'2' if kid[0] in 'AG' else '1'}-?", 'end'))
            if ctx == 'bman' and kid[0] == 'H':
                link, kid_ctx = (('a1-3', 'arm3'), ('a1-6', 'arm6'))[i] if pair else (link, 'arm')
            elif ctx in ('arm3', 'armx') and kid[0] == 'H':
                link, kid_ctx = 'a1-2', 'armx'
            elif ctx == 'arm6' and kid[0] == 'H':
                link, kid_ctx = ('a1-3', 'a1-6')[i] if pair else 'a1-3/6', 'armx'
            elif ctx.startswith('arm') and kid[0] == 'N' and i:
                link = {'arm3': 'b1-4', 'arm6': 'b1-6'}.get(ctx, 'b1-4/6') if i == 1 else 'b1-?'
            branches.append(f"{render(kid, kid_mono, kid_ctx)}({link})")
        branches.sort(key = lambda b: (-b.count('('), b))
        return (branches[0] if branches else '') + ''.join(f"[{b}]" for b in branches[1:]) + mono

    root = nodes[0]
    return render(root, 'GlcNAc' if root[0] == 'N' else _PGLYCO_MONO[root[0]], 'core0' if root[0] == 'N' else 'end')


def linucs_to_iupac(linucs: str # Glycan in LINUCS format, as used by GLYCOSCIENCES.de
                    ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from LINUCS, such as [][b-D-GlcpNAc]{[(4+1)][b-D-Manp]{}}, to barebones IUPAC-condensed format"
    stack = [['', '', []]]
    for m in re.finditer(r'\[(?:\(([\d?-]+)\+([\d?-]+)\))?\]\[([^\]]+)\]\{|\}', linucs):  # every residue opens as [(parent pos+own pos)][residue]{ and its children close with }
        if m.group() != '}':
            child, parent = ('?' if g == '-1' else g for g in m.group(2, 1))
            stack.append([f"({child}-{parent})" if m.group(1) else '', m.group(3).replace('-', ''), []])
            continue
        link, res, kids = stack.pop()
        stack[-1][2].append((kids[0] if kids else '') + ''.join(f'[{k}]' for k in kids[1:]) + res + link)
    if len(stack) != 1 or len(stack[0][2]) != 1:
        raise ValueError(f"'{linucs}' is not a well-formed LINUCS string; expected balanced [linkage][residue]{{children}} blocks")
    return stack[0][2][0]


def glytoucan_to_glycan(ids: str | list[str], # GlyTouCan ID(s) or glycan(s)
                        revert: bool = False, # Whether to map glycans to IDs; default:False
                        verbose: bool = True # Whether to print missing entries; default:True
                        ) -> str | list[str]: # Glycan(s) or ID(s), a single string for a single string input
    "Convert between GlyTouCan IDs and IUPAC-condensed glycans"
    if not hasattr(glytoucan_to_glycan, 'glycan_dict'):
        has_id = loader.df_glycan.dropna(subset = ['glytoucan_id'])  # a glycan without a GlyTouCan ID would otherwise map to NaN instead of being reported as missing
        glycan_dict = dict(zip(has_id.glytoucan_id, has_id.glycan))
        with lzma.open(_parent / "glytoucan_ids.json.xz", 'rt', encoding = 'utf-8') as f:  # bin/build_glytoucan_ids.py: a sequence, or the ID whose sequence it takes, per ID outside df_glycan or on several df_glycan glycans
            extra = json.load(f)
        glycan_dict |= {k: v for k, v in extra.items() if v not in glycan_dict and v not in extra}
        glytoucan_to_glycan.glycan_dict = glycan_dict | {k: glycan_dict.get(v, v) for k, v in extra.items() if v in glycan_dict or v in extra}
        glytoucan_to_glycan.id_dict = dict(zip(has_id.glycan, has_id.glytoucan_id))
    lookup = glytoucan_to_glycan.id_dict if revert else glytoucan_to_glycan.glycan_dict
    result, not_found = [], []
    for item in ([ids] if isinstance(ids, str) else ids):
        if item in lookup:
            result.append(lookup[item])
        else:
            result.append(item)
            not_found.append(item)
    # Print missing items if any
    if not_found and verbose:
        msg = 'glycans' if revert else 'IDs'
        print(f'These {msg} are not in our database: {not_found}')
    return result[0] if isinstance(ids, str) else result


def GAG_disaccharide_to_iupac(input_dsc: str # Disaccharide structural code (DSC) for GAGs
                              ) -> str: # Basic IUPAC-condensed format
    "Convert disaccharide GAG codes like D2A6 into L-4dThrHexA4en2S(?1-?)GlcNAc6S"
    return f"{_GAG_NON_RED[input_dsc[0]]}{_GAG_NON_RED_SULF[input_dsc[1]]}(?1-?){_GAG_HEXOSAMINE[input_dsc[2]]}{_GAG_HEXOSAMINE_SULF[input_dsc[3:]]}"


def nglycan_stub_to_iupac(nglycan_stub: str # Glycan in a N-glycan stub format
                          ) -> str: # Basic IUPAC-condensed format
    "Convert glycan from N-glycan stub to barebones IUPAC-condensed format"
    nglycan_stub = nglycan_stub.replace("(Man)3(GlcNAc)2", "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc").replace("Deoxyhexose", "Fuc")
    parts_dict, _, nglycan_stub = nglycan_stub.rpartition('+')
    parts_dict = {x.split(')')[0].replace('(', ''): int(x.split(')')[1]) for x in re.findall(r'\([^)]+\)\d+', parts_dict)}
    parts = ''.join([f"{{{p}(?1-?)}}" * v for p, v in parts_dict.items()])
    return f"{parts}{nglycan_stub}"


@lru_cache(maxsize = 4096)
def _kcf_default_l(name: str # Residue name without D-/L-
                   ) -> bool: # Whether glycowork reads this name as L
    "KEGG states every L (LFuc) and means D by a bare name, so its Fuc is D-Fuc; heptoses such as DLGlcHep carry their configuration in the name"
    from glycowork.motif.smiles import ENANTIOMER  # smiles.py is built on graph.py, which imports this module
    return bool(re.match(rf"(?:{'|'.join(sorted((k for k, v in ENANTIOMER.items() if v == 'L' and not re.match('[DL][DL]', k)), key = len, reverse = True))})f?(?![a-z])", name))


def kcf_to_iupac(kcf_string: str # Glycan sequence in KCF format
                 ) -> str: # IUPAC-condensed format glycan sequence
    """Convert KCF format glycan sequence to IUPAC-condensed format"""
    lines = [line.strip() for line in kcf_string.strip().split('\n') if line.strip() and not line.strip().startswith('///')]
    nodes, edges = {}, []
    section = None
    node_count, edge_count = 0, 0
    for line in lines:
        if line.startswith('ENTRY'):
            continue
        elif line.startswith('NODE'):
            section = 'NODE'
            node_count = int(line.split()[1])
            continue
        elif line.startswith('EDGE'):
            section = 'EDGE'
            edge_count = int(line.split()[1])
            continue
        if section == 'NODE' and len(nodes) < node_count:
            parts = line.split()
            l_form, anhydro, name = re.fullmatch(r'(L(?=[A-Z][a-z]|\d))?(\d,\d-Anhydro-)?(.*)', multireplace(parts[1], _KCF_NAMES).removeprefix('D/L')).groups()  # L3,6-Anhydro-Gal; an open configuration is the default one
            name = f"{anhydro or ''}{('' if l_form else 'D-') if _kcf_default_l(name) else 'L-' if l_form else ''}{name}"
            nodes[int(parts[0])] = re.sub(r'^D(?=[A-Z][a-z]|\d)', 'D-', name if name.startswith(('dHex', 'nHep')) else name[0].upper() + name[1:])  # capitalize() would turn GlcA, IdoA, Neu5Gc into Glca (Glc-alpha), Idoa, Neu5gc
        elif section == 'EDGE' and len(edges) < edge_count:
            parts = line.split()
            donor_node, _, linkage_info = parts[1].partition(':')
            acceptor_node, _, acceptor_carbon = parts[2].partition(':')
            anomeric, donor_carbon = re.fullmatch(r'([ab?]?)(.*)', linkage_info).groups()  # 2:b1, or 2:1 with an unknown anomer
            edges.append({'donor': int(donor_node), 'acceptor': int(acceptor_node), 'anomeric': anomeric, 'donor_carbon': donor_carbon or '?',
                          'acceptor_carbon': re.sub(r'^[ab?](?=\d)', '', acceptor_carbon) or '?'})  # sucrose states the anomer of both residues, 1:b2 2:a1
    for edge in edges:
        if not edge['anomeric'] and edge['acceptor_carbon'] == '?' and edge['donor_carbon'] != '?' and re.fullmatch(_MOD_NAMES, nodes[edge['acceptor']]):  # a residue pointing at its substituent (4:2 3), which KEGG also writes the other way round (3 4:2)
            edge.update(donor = edge['acceptor'], acceptor = edge['donor'], donor_carbon = '?', acceptor_carbon = edge['donor_carbon'])
    for edge in [e for e in edges if nodes[e['donor']] == 'Protein']:  # the protein on the ethanolamine of a GPI anchor
        del nodes[edge['donor']]
        edges.remove(edge)
    for edge in [e for e in edges if nodes[e['donor']] == 'EtN' and nodes[e['acceptor']] == 'P']:  # a phosphate that carries an ethanolamine is PEtN
        nodes[edge['acceptor']] = 'PEtN'
        del nodes[edge['donor']]
        edges.remove(edge)
    aglycone = []
    for edge in [e for e in edges if nodes[e['acceptor']] in ('Asn', 'Ser', 'Thr', 'Cer', 'Ser/Thr', 'Protein', 'PP-Dol', 'PP-Und')]:  # no residue of the glycan, whichever atom KEGG links it through; canonicalize_iupac only keeps the first four
        carrier = nodes.pop(edge['acceptor'], '')
        aglycone += [f"1{carrier}"] if carrier in ('Asn', 'Ser', 'Thr', 'Cer') else []
        edges.remove(edge)
    children = {node_id: [] for node_id in nodes}
    for edge in edges:
        children[edge['acceptor']].append(edge)
    donors = {edge['donor'] for edge in edges}
    reducing_end = next((node_id for node_id in nodes if node_id not in donors), max(nodes))

    def build_iupac(node_id: int):
        subs = [e for e in children[node_id] if re.fullmatch(_MOD_NAMES, nodes[e['donor']]) and not children[e['donor']]]  # KEGG writes substituents (S, P, Me, Ac) as their own nodes
        stem, form = re.fullmatch(r'(.*?)(-[a-z]+)?', nodes[node_id]).groups()
        core, *written = re.split(r'(?=\d[A-Z])', stem)
        mods = written + (aglycone if node_id == reducing_end else []) + [f"{'O' if e['acceptor_carbon'] == '?' else e['acceptor_carbon']}{nodes[e['donor']]}" for e in subs]
        monosaccharide = core + ''.join(sorted(mods, key = lambda m: m[0] if m[0].isdigit() else ':') if len(mods) > len(written) or core == 'Neu' else mods) + (form or '')  # by position, also where KEGG leads with the N-acyl of a sialic acid (Neu5Gc4Ac)
        node_children = sorted((e for e in children[node_id] if e not in subs), key = lambda e: int(e['acceptor_carbon']) if e['acceptor_carbon'].isdigit() else -1, reverse = True)
        child_strings = [f"{build_iupac(e['donor'])}({e['anomeric'] or ('?' if e['donor_carbon'] in ('1', '2', '?') and not nodes[e['donor']].endswith('-ol') else '')}{e['donor_carbon']}-{e['acceptor_carbon']})" for e in node_children]
        return (child_strings[0] if child_strings else '') + ''.join(f'[{c}]' for c in child_strings[1:]) + monosaccharide

    return build_iupac(reducing_end)


def glycan_to_kcf(glycan: str, # Glycan in IUPAC-condensed format
                  entry: str = 'glycowork' # Name on the ENTRY line, which has to differ between the glycans of one file
                  ) -> str: # Glycan in KCF as KEGG GLYCAN writes it, with node 1 at the reducing end
    "Convert glycan from IUPAC-condensed to KCF (KEGG Chemical Function format), e.g., for KEGG's KCaM search or the RINGS tools"
    from glycowork.motif.graph import _glycan_graph
    if '{' in glycan or glycan.startswith('['):
        raise ValueError(f"'{glycan}' has floating parts or is a repeating unit, which KCF cannot write.")
    graph = _glycan_graph(glycan)
    labels = {n: d['string_labels'] for n, d in graph.nodes.items()}
    nodes = []  # (name, parent, donor, acceptor), in the order KEGG numbers them: breadth-first from the reducing end, substituents first, higher positions first
    queue = [(max(graph.nodes), None, '', '?')]  # the reducing end is the highest node, and edges run from parent via linkage to child

    def rank(acceptor: str) -> int:
        return max((int(p) for p in re.findall(r'\d+', acceptor)), default = 0)

    while queue:
        node, parent, donor, acceptor = queue.pop(0)
        label = labels[node]
        if parent is None and (aglycone := re.search(r'(?<=[A-Za-z])1(Ser|Thr|Asn|Cer)', label)):  # its anomer stays open, as glycowork does not hold one
            label = label[:aglycone.start()] + label[aglycone.end():]
            nodes.append((aglycone.group(1), None, '', '?'))
            parent, donor, acceptor = 0, '1', '1' if aglycone.group(1) == 'Cer' else '?'  # KEGG's Cer has a position, its amino acids none
        links = []
        for linkage in graph.succ[node]:
            if not (link := re.fullmatch(r'([ab]?)\??([\d?]*)-([\d?/]+)', labels[linkage])):
                raise ValueError(f"'{labels[linkage]}' in '{glycan}' is not a linkage KCF can write.")
            links.append((link.group(3), link.group(1) + link.group(2).replace('?', ''), graph.succ[linkage][0]))
        linked = {donor.lstrip('ab')} | {p for acc, _, _ in links for p in acc.split('/')}
        subs = [m for m in re.finditer(r'([\dO])(PEtN|S|P)(?![A-Za-z])', label) if m.group(1) not in linked]  # KEGG's own nodes, except on a linked position: a phosphodiester stays with its residue (GlcNAc1P(a1-6)Man)
        name = ''.join(label[start:end] for start, end in zip([0] + [m.end() for m in subs], [m.start() for m in subs] + [len(label)]))
        anhydro, dl, rest = re.fullmatch(r'(\d,\d-Anhydro-)?(?:([DL])-)?(.*)', name).groups()
        if anhydro and dl == 'D' and not _kcf_default_l(rest):  # 2,5-Anhydro-D-Tal, which KEGG has no spelling for, stays as it is
            dl, rest = None, f"D-{rest}"
        prefix = ('' if _kcf_default_l(rest) else 'D') if dl == 'D' else 'L' if dl == 'L' or _kcf_default_l(rest) else ''
        rest = re.sub(r'(?<=\d)Fo(?![a-z])', 'Formyl', re.sub(r'^(Neu)(.*?)(5[AG]c)', r'\1\3\2', rest))
        rest = re.sub(r'^Oli(?=\d)', '2,6daraHex', re.sub(r'^Dig(?=\d(?:Ac|Me))', '2,6dribHex', rest))
        name = {'L-4dThrHexA4en': 'L4-en-thrHexA', 'Dig3Me': 'Cym', 'Ins': 'Ino'}.get(name, f"{prefix}{anhydro or ''}{rest}")
        this = len(nodes)
        nodes.append((name, parent, donor, acceptor))
        for m in sorted(subs, key = lambda m: rank(m.group(1)), reverse = True):
            nodes.append(('P' if m.group(2) == 'PEtN' else m.group(2), this, '', '?' if m.group(1) == 'O' else m.group(1)))
            if m.group(2) == 'PEtN':
                nodes.append(('EtN', len(nodes) - 1, '', '?'))
        queue += [(child, this, d, acc) for acc, d, child in sorted(links, key = lambda k: rank(k[0]), reverse = True)]
    depths, kids = [], [[] for _ in nodes]
    for i, (_, parent, _, acceptor) in enumerate(nodes):
        depths.append(0 if parent is None else depths[parent] + 1)
        if parent is not None:
            kids[parent].append((-rank(acceptor), i))
    rows, leaves = [0.0] * len(nodes), [0]

    def place(i: int) -> None:
        "Lays out a subtree from the top down: one row per leaf, each parent centered on its branches, higher positions on top, as in KEGG"
        if not kids[i]:
            rows[i] = -8.0 * leaves[0]
            leaves[0] += 1
            return
        order = [k for _, k in sorted(kids[i])]
        for k in order:
            place(k)
        rows[i] = (rows[order[0]] + rows[order[-1]]) / 2

    place(0)
    width, shift = max(len(n[0]) for n in nodes) + 2, (max(rows) + min(rows)) / 2
    node_lines = [f"{'':12}{i + 1:<4}{n[0]:<{width}}{(max(depths) / 2 - depths[i]) * 8:>6g}{rows[i] - shift:>6g}" for i, n in enumerate(nodes)]
    edge_lines = [f"{'':12}{i:<6}{str(i + 1) + (':' + n[2] if n[2] else ''):<8}{n[1] + 1}{':' + n[3] if n[3] != '?' else ''}" for i, n in enumerate(nodes) if i]
    return '\n'.join([f"ENTRY       {entry:<28}Glycan", f"NODE        {len(nodes)}", *node_lines, f"EDGE        {len(nodes) - 1}", *edge_lines, '///'])


def check_nomenclature(glycan: str # Glycan string to check
                       ) -> None: # Raises with the reason if not convertible
    "Check whether glycan has correct nomenclature for glycowork"
    if not isinstance(glycan, str):
        raise TypeError("Glycan sequences must be formatted as strings")
    if re.search(r'[\^|]', re.sub(r'\{[^{}]*\}', '', glycan)):
        raise ValueError(
            "'^' and '|' are only meaningful inside floating bits, e.g., {Gal(b1-4)[Fuc^(a1-3)]GlcNAc|GlcNAc(b1-4)[Fuc^(a1-6)]GlcNAc}")
    for bit in re.findall(r'\{([^{}]*)\}', glycan):
        if '^' in bit and any(a.count('^') != 1 for a in bit.split('|')):
            raise ValueError(f"Each alternative of an anchored floating bit needs exactly one '^': {bit}")


@lru_cache(maxsize = 4096)
def _last_carbon(residue: str # Monosaccharide token, such as 'GlcNAc6S', 'Neu5Gc' or 'Ara-ol'
                 ) -> int | None: # Highest position a linkage can use, or None if the residue has no defined skeleton
    "Number of carbons in a residue's backbone, plus the two of an N-glycolyl group, whose O-11 links oligo-Neu5Gc"
    from glycowork.motif.smiles import _split_token, GlycanSMILESError
    try:
        skeleton, mods, _, form, _ = _split_token(residue)
        return len(_wurcs_backbone(skeleton, form = form)[0]) + (2 if any(m.endswith('Gc') for _, m in mods) else 0)
    except (GlycanSMILESError, ValueError, KeyError):  # wildcards (Sia, HexN), cyclitols (Ins), and anything else without a plain backbone
        return None


def _clear_impossible_positions(glycan: str, # Glycan in IUPAC-condensed format
                                verbose: bool = False # Whether to print each position that is cleared
                                ) -> str: # Glycan with every acceptor position past the last carbon of its residue set to ?
    "Sets acceptor positions that their residue does not have, as in Gal(b1-9)Glc, to ?"
    if '{' in glycan or not re.search(r'-\d+[)/]', glycan):
        return glycan
    from glycowork.motif.graph import glycan_to_edges
    try:
        nodes, edges = glycan_to_edges(glycan)
    except Exception:  # whatever cannot become a graph is reported by the function that needs one
        return glycan
    parts = re.split(r'([()\[\]])', glycan)
    tokens = [i for i, part in enumerate(parts) if part and part not in '()[]']
    if [parts[i] for i in tokens] != list(nodes.values()):  # node k is the k-th token of the string
        return glycan
    for parent, child in edges:
        if not (link := re.fullmatch(r'([ab?]?(?:\d+|\?)-)([\d?/]+)', nodes[child])) or not (last := _last_carbon(nodes[parent])):
            continue  # child is a residue, or the linkage's acceptor has no defined skeleton
        kept = [p for p in link.group(2).split('/') if not p.isdigit() or 1 <= int(p) <= last]
        if len(kept) < len(link.group(2).split('/')):
            label = link.group(1) + ('/'.join(kept) or '?')
            if verbose:
                print(f"Linkage ({nodes[child]}) in '{glycan}' uses a position that {nodes[parent]} does not have (it has positions 1 to {last}), so it is set to ({label}); "
                      "there may be a typo or an error, please re-check the input.")
            parts[tokens[child]] = label
    return ''.join(parts)


def sanitize_iupac(glycan: str, # Glycan string to check
                   verbose: bool = False # Whether to print the linkage positions that were set to ? because their residue does not have them
                   ) -> str: # Sanitized glycan string
    """Sanitize IUPAC glycan sequence by identifying and correcting chemical impossibilities."""
    # Handle positions past the last carbon of a residue, as in Gal(b1-9)Glc
    glycan = _clear_impossible_positions(glycan, verbose = verbose)
    # Handle NAc special case (any sugar with NAc can't have linkage at position 2)
    glycan = re.sub(r'([A-Za-z]+\^?)\(([ab?][1-2])-2\)(?=[A-Za-z]+NAc\^?)', r'\1(\2-?)', glycan)
    # Handle modifications (can't have a linkage to a position that's modified, except through a phosphate, as in the phosphodiesters GlcNAc(b1-6)Man6P or Rib5P-ol(1-5)Rib5P-ol)
    glycan = re.sub(r'\(([ab?][1-2])-(\d)\)([A-Za-z]+\2[A-OQ-Z]\^?)', r'(\1-?)\3', glycan)
    # Handle branched cases with same linkage position
    for match in re.finditer(
            r'([A-Za-z]+\^?)\(([ab?][1-2])-(\d)\)\[((?:[A-Za-z]+\^?\([ab?][1-2]-\d\))*)([A-Za-z]+\^?)\(([ab?][1-2])-(\3)\)\]',
            glycan):
        glycan = glycan.replace(match.group(0), f'{match.group(1)}({match.group(2)}-?)[{match.group(4)}{match.group(5)}({match.group(6)}-?)]')
    return glycan


def transform_repeat_glycan(glycan: str # Glycan string to check
                            ) -> tuple[str, bool]: # Glycan string with converted repeat structure, if necessary, and whether glycan is repeat
    """Transform -1)Fruf(b2-3)Fruf(b2- repeat structure into Fruf(b2-3)Fruf(b2-1)Fruf"""
    if glycan.startswith("-"):
        match = re.match(r"(-P)?(-\d+\))(\[[^\]]*\])?([A-Za-z0-9,.-]+)(.*)", glycan)
        if match:
            phospho, linkage, brackets, first_mono, remainder = match.groups()
            brackets = brackets or ""
            phospho = phospho or ""
            glycan = brackets + first_mono + remainder + phospho + linkage + (brackets if '(' not in brackets else '') + first_mono
            glycan = re.sub(r'(\w+)\(([\w\?])(\d+)-P-(\d+)\)', lambda m: f"{m.group(1)}{m.group(3)}P({m.group(2)}{m.group(3)}-{m.group(4)})", glycan)
            return re.sub(r"-ol(\d+)P", r"\1P-ol", glycan).replace('--', '-'), True
    return glycan, False


def looks_like_linearcode(glycan: str # Glycan string in any nomenclature
                          ) -> bool: # Whether glycan reads as LinearCode
    "Checks whether a glycan string is in LinearCode, such as Ab4GNb2Ma3(Ab4GNb2Ma6)Mb4GNb4GN"
    glycan = re.sub(r'(?:#|:)(?:Cer|C)$', '', glycan.strip())  # a ceramide aglycone, Ab4G#Cer
    if re.fullmatch(r'(?:GN|AN|NN|NJ|NG|ZN)[\'^~]?[abx?]?', glycan):  # a lone residue with a two-letter code, which no other nomenclature writes
        return True
    if not glycan or '-' in glycan or any(sig in glycan for sig in ('RES', 'S=', '@')):
        return False
    if re.search(r'[^A-Za-z0-9\[\]\(\),/;? =%\'^~]', glycan) or re.search(r'[A-Z]\d|[a-z]{2}', re.sub(r'\[[^\]]*\]', '',
                                                                                                     glycan)):  # a LinearCode residue is one or two capitals followed by its anomer, unlike Oxford counts (A2G2Ga2) or IUPAC names (GlcAb1,3GalNAc)
        return False
    base = r'(?:GN|AN|NN|NJ|NG|ZN|G|A|M|N|K|W|L|I|H|F|X|B|R|U|O|P|E|Z)[\'^~]?'
    mod = r'(?:Q|PE|IN|ME|NS|N|T|P|PC|PYR|S|SH|EP)'
    br = rf'(?:\[(?:[\d?]*(?:,[\d?]+)*(?:{mod}),?)+\]|\[(?:{base})[abx?]\d+(?:/\d+)?\])?'
    pattern = re.compile(rf'{base}{br}[abx?](?:\d+(?:/\d+)?|\?)', re.ASCII)
    depth = 0
    for ch in glycan:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth < 0:
                return False
    if depth:
        return False
    return bool(pattern.search(glycan))


def looks_like_oxford(glycan: str # Glycan string in any nomenclature
                      ) -> bool: # Whether glycan reads as Oxford nomenclature
    "Checks whether a glycan string is in Oxford nomenclature, such as FA2G2S(6)2 or M5"
    if glycan == "Bi":
        return True
    if OXFORD_MANN_ONLY.fullmatch(glycan):
        return True
    if OXFORD_LONE_RESIDUE.fullmatch(glycan):
        return False
    if '-' in glycan and all(part in lib for part in glycan.split('-')):  # GlcA2S-GlcNS6S and GalNAc4S-GlcA are chains of residues, not A2S and A4S
        return False
    if not OXFORD_HAS_NONZERO_DIGIT.search(glycan):
        return False
    if re.search(r'(?<![A-Za-z])[HN]\d', glycan):  # Hex/HexNAc counts mark a composition (H9N2, H5N4F1A2); oxford_to_iupac has no reading for them and would silently return a bare core
        return False
    if OXFORD_FORBIDDEN_LINKAGE.search(glycan):
        return False
    if OXFORD_FORBIDDEN_IUPAC.search(glycan):
        return False
    if not OXFORD_REQ_TOKEN.search(glycan):
        return False
    if OXFORD_ALLOWED_TOKEN.sub('',
                                glycan):  # anything outside the Oxford vocabulary disqualifies
        return False
    return bool(OXFORD_BODY.fullmatch(glycan))


def _sort_mono_mods(m):
    if m.group() in lib:
        return m.group()
    match = re.match(r'(Neu5Ac|Neu5Gc|[A-Z][a-z]{2,})(.*)', m.group())
    if not match or not match.group(2):
        return m.group()
    base, mod_str = match.group(1), match.group(2)
    mods = _MOD_UNIT.findall(mod_str)
    if ''.join(mods) != mod_str or len(mods) < 2:
        return m.group()
    non_numeric = sorted((x for x in mods if not x[0].isdigit()), key = lambda x: (0 if x in ('NAc', 'NGc') else 1 if x == 'A' else 2, x))  # a bare uronic A follows the N-acyl but precedes the rest, as in GalNAcA and GalAN
    numeric = sorted((x for x in mods if x[0].isdigit()), key = lambda x: int(re.match(r'\d+', x).group()))
    return base + ''.join(non_numeric) + ''.join(numeric)


def _sia_onto_neu(glycan: str # Glycan in IUPAC-condensed nomenclature
                  ) -> str: # Glycan with a2-8 for sialic acids of unknown position on a Neu acceptor
    "Gives Neu5Ac/Neu5Gc(a2-?) the a2-8 default when its acceptor, past any brackets in between, is a Neu, as in Neu5Ac(a2-?)[Neu5Ac(a2-?)]Neu5Ac; _POST_PROCESS then gives the rest a2-3/6"

    def onto_neu(m):
        i = m.end()
        depth = 0
        while i < len(glycan) and (depth or glycan[i] in '[]'):  # a ']' closes the branch the linkage ends, a '[' opens a sibling branch to skip whole
            depth = max(depth + {'[': 1, ']': -1}.get(glycan[i], 0), 0)
            i += 1
        return m.group(1) + '8)' if glycan.startswith('Neu', i) else m.group()

    return re.sub(r'(5[AG]c\(a2-)\?\)', onto_neu, glycan)


def canonicalize_iupac(glycan: str | int | list[str] | pd.Series  # Glycan sequence in any supported format, or a list, tuple, array, Series, or Index of them
                       ) -> str | list[str] | pd.Series:  # Standardized IUPAC-condensed format; a list for a list/tuple/array, a Series/Index with the same index for a Series/Index
    "Convert glycan(s) from IUPAC-extended, LinearCode, GlycoCT, WURCS, Oxford, GLYCAM, GlycoWorkBench, pGlyco, StrucGP, CSDB-linear, KCF, SMILES, LINUCS, GlyConnect IDs, and GlyTouCanIDs to standardized IUPAC-condensed format"
    if 'pandas' in sys.modules and isinstance(glycan, (pd.Series, pd.Index)):
        return glycan.map(_canonicalize_iupac)
    if isinstance(glycan, (list, tuple)) or ('numpy' in sys.modules and isinstance(glycan, np.ndarray)):  # only a loaded numpy can have made an array, and checking for one would load it
        return [_canonicalize_iupac(g) for g in (glycan if isinstance(glycan, (list, tuple)) else glycan.tolist())]  # tolist gives Python ints, so GlyConnect IDs from an int array are recognized
    return _canonicalize_iupac(glycan)


@lru_cache(maxsize = None)
def _canonicalize_iupac(glycan: str | int  # Glycan sequence in any supported format
                        ) -> str:  # Standardized IUPAC-condensed format
    "Cached single-glycan worker of canonicalize_iupac"
    if isinstance(glycan, int):
        glycan = str(glycan)
        glycan = GLYCONNECT_TO_GLYTOUCAN.get(glycan, glycan)
    if not isinstance(glycan, str) or not glycan.strip():
        raise ValueError(
            f"canonicalize_iupac needs a non-empty glycan string but got {glycan!r}; empty cells/NaN have to be filtered out of your data first.")
    if glycan.startswith("ENTRY"):
        glycan = kcf_to_iupac(glycan)
    elif glycan.lstrip().startswith('<?xml') or '<sugar' in glycan:  # GlycoCT XML, read before the spaces between its attributes are stripped
        glycan = glycoctxml_to_iupac(glycan)
    glycan = re.sub('[\u2010-\u2015\u2212]', '-', glycan.strip()).replace(' ', '')  # hyphen, non-breaking hyphen, figure/en/em dash, and minus sign from PDF copy-paste all mean '-'
    glycan = _COMP_ADDUCT.sub('', glycan)  # an ion written after the glycan, 'FA2G2S1 [M+Na]+' or 'N4H5F1+Ammonium(+17)', names that glycan
    glycan, delta_ua = _DELTA_UA.subn('L-4dThrHexA4en', re.sub(r'(?<=Glc|Ido|Gal|Man|Hex)UA', 'A', glycan)) if 'UA' in glycan or 'Δ' in glycan or '∆' in glycan else (glycan, 0)  # GlcUA and IdoUA are GlcA and IdoA; ΔUA is L-4dThrHexA4en, as in the disaccharide codes (D2S6)
    if 'S)' in glycan or 'P)' in glycan:
        glycan = re.sub(r'(?<=[A-Za-z])\((\d[SP](?:,\d[SP])*)\)(?![A-Z])', lambda m: m.group(1).replace(',', ''), glycan)  # a sulfate or phosphate in parentheses behind its residue: IdoA(2S)-GlcNS(6S), GlcNS(3S,6S), Gal(6S)b1-4GlcNAc
    if '//' in glycan:
        glycan = CSDB_COMMENT.sub('', glycan)
    if 'Subst' in glycan or 'subst' in glycan:
        glycan = CSDB_SUBSTITUENT.sub('Substituent', glycan)
    glycan = re.sub(r'^(["\'])(.*?)\1$', r'\2', glycan)
    glycan = re.sub(r"(?<=-)[ON]-?(?=\)?(?:Ser|Thr|Asn|Cer)(?:/(?:Ser|Thr))?$)|(?<=1)'(?=\)?Cer$)", '', glycan)  # glycosidic atom and primed aglycone carbon: GalNAca1-O-Ser to GalNAca1-Ser, GlcNAc(b1-N)Asn to GlcNAc(b1-)Asn, Glcb1-1'Cer to Glcb1-1Cer
    if re.search(r'\([abx?αβ]\d', glycan):  # with parenthesized linkages elsewhere, a bare Gal(b1-3)GalNAca1-Ser is left unread, so give it the (a1-)Ser form
        glycan = re.sub(r'(?<=[a-z])([abx?αβ])1-(?=(?:Ser|Thr|Asn)$)', r'(\g<1>1-)', glycan)
    glycan = re.sub(r'(?:\(?[abx?αβ]?1?-\??\)?|-[abx?αβ]-)?(?:Ser/Thr|Thr/Ser)$', '', glycan)  # an either-or peptide attachment names no aglycone: GalNAca1-Ser/Thr to GalNAc
    if glycan in lib and 'Xlu' not in glycan:  # lib still holds xylulose under glycowork's name up to 1.12 (Xluf)
        return glycan
    glycan = re.sub(r'^G([01])(F?)-(?:N|GN|GlcNAc)$', lambda m: f"{'F' if m[2] else ''}A1{'G1' if m[1] == '1' else ''}", glycan, flags = re.IGNORECASE)  # IgG names: G0F-N lacks an antennary GlcNAc (FA1), whereas G0FN, which the separator-free lookup below would also give it, is bisected
    mapped_glycan = GLYCAN_MAPPINGS.get(re.sub(r'[-_]', '', glycan.lower()))
    from glycowork.motif.smiles import smiles_to_iupac, looks_like_smiles, SKELETONS
    is_residue = lambda name: name != 'GroN' and (name in lib or (stem := _MONO_STEM.sub('', name)) in lib or stem in SKELETONS or re.match(r'(?:[DL]-)?\dd', name) is not None)  # Talf, Psi, 3d6dHex, and L-4dThrHexA4en2S are residues that lib lacks, not substituents; serinol (GroN) is the amide of a uronic acid, not an aminated glycerol
    if mapped_glycan and not (glycan[-1] in 'ab' and glycan[
        :-1].rstrip('-_') in lib):  # 'Gala' and 'Gal-a' are Gal with an a-anomer, not the alpha-Gal epitope 'gala'
        return mapped_glycan
    if _COMP_TABLE_FORM.fullmatch(glycan):  # HexNAc(4)Hex(5)Fuc(1) (Byonic, MSFragger) or {Hex:5; HexNAc:4} (GlycReSoft), but not Oxford's A2G2S(6)
        raise ValueError(f"'{glycan}' is a composition, not a glycan sequence; use canonicalize_composition instead.")
    try:  # CSDB Linear; residues glycowork has no name for and repeats within a chain (/n=?/) go on to the generic reading below
        csdb = csdb_to_iupac(glycan) if _CSDB_LINEAR.search(glycan) else None
    except ValueError:
        if '<<' in glycan:  # alternatives of different residues or groups are two glycans, which the generic reading would garble
            raise
        csdb = None
    csdb_repeat = bool(csdb) and glycan.startswith('-')  # a CSDB repeating unit, which csdb_to_iupac has closed already
    if bool(re.match(r'^G\d{5}[A-Z]{2}$', glycan)):  # GlyTouCan ID hook
        glytoucan_in = glycan
        glycan = glytoucan_to_glycan(glycan, verbose = False)
        if glycan == glytoucan_in:
            return glytoucan_in
    # Check for different nomenclatures: CSDB Linear, LINUCS, LinearCode, IUPAC-extended, GlycoCT, WURCS, Oxford, GLYCAM, GlycoWorkBench, GlyTouCanIDs
    elif csdb:
        glycan = csdb
    elif glycan.startswith('[]['):
        glycan = linucs_to_iupac(glycan)
    elif ';' in glycan or re.search(r'[A-Z][\'^~\]]?[#:]Cer$', glycan):  # LinearCode's peptide or ceramide, which also marks a lone residue (G#Cer)
        glycan = linearcode_to_iupac(glycan)
    elif bool(re.match(r'0\d', glycan)):  # GlySeeker codes start with 01, whereas 0dHex is a monosaccharide
        glycan = glyseeker_to_iupac(glycan)
    elif bool(re.match(r'[^o]-[LD]-|[αβab?]-[A-Z][a-z]{2}[pf]|[DL]-[A-Z][A-Za-z0-9]*-ol-\(',
                           glycan)):  # an IUPAC-extended glycan can start with an alditol, D-Rib5P-ol-(5→1)-...
        glycan = iupac_extended_to_condensed(glycan)
    elif 'RES' in glycan:
        glycan = glycoct_to_iupac(glycan)
    elif 'S=' in glycan:
        glycan = wurcs_to_iupac(glycan)
    elif (glycan.endswith(('-OH', '-OME')) and '(' not in glycan) or bool(re.search(r'\d[DL](?![DL][A-Z])[A-Z]',
                                                                                        glycan)):  # GLYCAM never parenthesizes, so Gal(b1-4)GlcNAc-OH is IUPAC with a free reducing end
        glycan = glycam_to_iupac(glycan)
    elif 'End--' in glycan or 'u--' in glycan or '$MONO,' in glycan or re.match(r'[A-Za-z0-9]+--[\d?][ab?]\d',
                                                                                    glycan):  # GlycoWorkbench starts with the reducing end: freeEnd, redEnd, or a label like 2AB, 2AA, PA; a fragment (B and C ions) does not, but carries its mass options
        glycan = glycoworkbench_to_iupac(glycan)
    elif bool(re.fullmatch(r'^[UDGIg][02][AaSH](0|3|4|6|9|10)$', glycan)):
        glycan = GAG_disaccharide_to_iupac(glycan)
    elif "(Man)3(GlcNAc)2" in glycan:
        glycan = nglycan_stub_to_iupac(glycan)
    elif _PGLYCO_TREE.fullmatch(glycan):
        glycan = pglyco_to_iupac(glycan)
    elif _STRUCGP_CODE.fullmatch(glycan):
        glycan = strucgp_to_iupac(glycan)
    elif looks_like_linearcode(glycan):
        glycan = linearcode_to_iupac(glycan)
    elif looks_like_oxford(glycan):
        glycan = oxford_to_iupac(glycan)
    elif looks_like_smiles(glycan):  # SMILES hook
        glycan = smiles_to_iupac(glycan)
    glycan = re.sub(r'^(?!-)(.*\((?:[abx?]?[12]))-?$', r'\1-?)', glycan)  # a sequence ending in an unterminated linkage keeps it as an open linkage; left alone, the dash is dropped further down and the dangling '(b1' later reads as an extra residue that shifts every main-chain linkage label in GlycoDraw. A repeat unit is exempt: its trailing linkage is closed by the leading one, not open
    if '-(' in glycan:
        glycan = re.sub(r'(?<=[A-Za-z\d])-(?=\([abαβx?]?[12](?:-|→))|(?<=[-→/>][\d?]\))-(?=[A-Z\d\[\]}])|(?<=[-→/>][\d?]\)\])-(?=[A-Z\d])', '', glycan)  # dashes around a parenthesized linkage, also at a branch and behind several positions: GlcA-(1→3)-GalNAc, Gal-(1→4)-[Fuc-(1→3)-]GlcNAc, Gal-(1→3/4)-GlcNAc
    # Canonicalize usage of monosaccharides and linkages
    # Anomeric indicator placed before parentheses
    if len(re.findall(r'\(', glycan)) == len(re.findall(r'[βα]\(', glycan)):
        glycan = re.sub(r'([βα])(\()', r'\2\1', glycan)
    ac_multi = r'\d+(?:,\d+)+Ac\d*|\d+Ac\d*(?:,\d+Ac\d*)+'  # Neu9,5Ac to Neu5Ac9Ac
    if ',' in glycan:
        glycan = re.sub(ac_multi, lambda m: ''.join(n+'Ac' for n in sorted(re.findall(r'\d+(?=,|Ac)', m.group()), key = int)), glycan)
        glycan = re.sub(r'(?:(?<![abαβ?\d])|(?<=Rha|Ara|Rib|Dha))((?:\d(?:[SP]|Me)?,)+\d)([SP]|Me)\d?(?![c-z])', lambda m: ''.join(x if x[-1] in 'SPe' else x + m.group(2) for x in m.group(1).split(',')), glycan)  # GlcNAc3,6S and GlcNAc3S,6S to GlcNAc3S6S, Rha2,3Me2 to Rha2Me3Me
    ac_to_nac = r'Ac\((?:\?1|1)-2\)(?P<branch>\[[^\]]*\])?(?P<prefix>[abx\?]?(?:[DL]-?)?)(?P<base>[A-Z][a-z]{2,})(?P<pflag>p)?N\b'  # Ac(1-2)bDGlcpN to bDGlcNAc
    glycan = re.sub(ac_to_nac, lambda m: f"{m.group('branch') or ''}{m.group('prefix') or ''}{m.group('base')}{m.group('pflag') or ''}NAc", glycan)
    glycan = re.sub(r'(?<=[SP]O3)H2?(?!e)', '', glycan)  # the free acid, GlcNAc6OSO3H
    glycan = CANONICALIZE.sub(lambda mo: mo.group() if mo.group() in ('aa', 'bb', 'a?') and (
        res := re.search(r'[A-Z][A-Za-z]*$', mo.string[:mo.start() + 1])) and res.group() in lib and mo.string[
                                                           mo.end():mo.end() + 1] != mo.group()[-1] else replace_dic[
        mo.group()],
                              glycan)  # Rhaa1-3, Ribb1-4, Rha?1-? are Rha/Rib with their anomer, not a doubled anomer (Rhaaa1-3 still is)
    glycan = re.sub(r'\(\((?=[abx?]?[12][-/])', '(',
                    glycan)  # accidental doubled parenthesis; only a linkage is ever wrapped twice, a nested branch such as ((3S)Gal is not
    glycan = re.sub(r'(\([abx?]?[12][-/][^()]*\))\)', r'\1', glycan)
    glycan = re.sub(r'\([abx?]?[12]-[\d?/]*\)', lambda m: re.sub(r'(?<=-)/+|/+(?=\))', '', m.group()), glycan)  # a stray slash before or after a linkage's positions, (?1-3/4/), stayed in place and turned a floating {Gal(?1-3/4/)} into a residue 'Gal?1-3/4/'
    glycan = multireplace(glycan, COMMON_ENANTIOMER)
    if 'Pyr' in glycan:
        glycan = re.sub(r'(?:[abx?][DLRSX?]-?)?Pyr\??\((\d+)-(\d+):\1-(\d+)\)((?:[abx?][DLX?]-?)?)([A-Z][A-Za-z]*)',
                        lambda m: f"{m.group(4)}{m.group(5)}{min(int(m.group(2)), int(m.group(3)))}Pyr{max(int(m.group(2)), int(m.group(3)))}Pyr",
                        glycan)  # xRPyr?(2-4:2-6)bDMan to bDMan4Pyr6Pyr
    if 'Anhydro' in glycan:
        glycan = re.sub(r'([ab\?]?)([DL]?)(\d+,\d+-Anhydro-)([A-Z][a-z]+)(\()?',  # aD3,6-Anhydro-Gal( to 3,6-Anhydro-Gal(a
                        lambda m: m.group() if not m.group(1) and not m.group(2) else
                        f"{m.group(3)}{COMMON_ENANTIOMER.get(f'{m.group(2)}-{m.group(4)}', (f'{m.group(2)}-' if m.group(2) else '') + m.group(4))}"
                        + (f"({m.group(1) or '?'}" if m.group(5) else ""), glycan)
    glycan = re.sub(r'(\d)A($|a)', r'\1Ac\2', glycan)  # 9Aa into 9Aca
    if ',' in glycan:
        glycan = re.sub(r'-([ab])-?(\d+),(\d+\)?)-', r'\1\2-\3', glycan)  # Inconsistent usage of dashes and commas, like in Neu5Ac-a-2,6-Gal-b-1,3-GlcNAc or Neu5Ac-a2,6-Gal-b1,3-GlcNAc
        glycan = re.sub(r'([A-Za-z]+\d+),(\d+)Pyr', r'\1Pyr\2Pyr', glycan)  # Gal4,6Pyr into Gal4Pyr6Pyr
        glycan = re.sub(r'(\d),([\d?])(?![dl-]|Ac)', r'\1-\2', glycan)  # Replace commas between numbers unless followed by 'd' (for multiple deoxy, as in DL-3,9dGalNon5NAc7NAc-ulosonic), 'l' (for lactone), '-' (for Anhydro), or 'Ac'
    if '{' in glycan and '}' not in glycan:
        glycan = f'{{{glycan[:glycan.index("{")]}?1-?}}{glycan[glycan.index("{")+1:]}'
    if '{' in glycan and '(' not in glycan:
        floaty = re.fullmatch(r'((?:\{[\dO?][SP]\})+)([^{}]+)', glycan)  # {OS}GlcNAc, a lone residue with floating substituents, is GlcNAcOS
        glycan = floaty[2] + re.sub(r'[{}]', '', floaty[1]) if floaty else glycan.replace('{', '(').replace('}', ')')
    # Trim linkers
    if '-' in glycan:
        glycan = re.sub(r'(?<=[a-z])1?-(?:O-)?(?=(?!(?:Ser|Thr|Asn|Cer|OMe|Me)$)[A-Z][^()\[\]{}\-]*$)', '-', glycan)  # GalNAca1-Sp8 or Glcb1-OCH2CH2NH2 to GalNAca-Sp8, trimmed below; amino acid, ceramide and methyl aglycones are kept
        last_dash = glycan.rindex('-')
        if bool(re.search(r'[a-zANPS]\-[a-zA-Z]', glycan[last_dash - 1:])) and not glycan[last_dash + 1:].startswith(('ol', 'onic', 'aric', 'ulos', 'uronic')) and glycan[
            last_dash + 1:] not in lib and _MONO_STEM.sub('', glycan[last_dash + 1:]) not in lib and glycan[last_dash + 1:-1] not in lib:  # alditol and acid suffixes (-ol, -onic, -aric, -ulosonic, -ulosaric, -uronic) are part of the residue, not a linker, and neither is a modified residue like the Tal6P of 2,5-Anhydro-Tal6P or a lone residue with its anomer (1,5-Anhydro-Hexb)
            tail_mono = re.match(r'[A-Z][A-Za-z]*', glycan[last_dash + 1:])
            glycan = glycan[:last_dash - 1] + glycan[last_dash + 1:] if glycan[last_dash - 1] in 'ab' and tail_mono and tail_mono.group() in lib else glycan[:last_dash]
    # Anomeric and steric indicators placed before monosaccharide (e.g., "bDGal(1-4)bDGlcNAc")
    glycan = re.sub(r'([abx\?])([DLX\?])([A-Z1-9][A-Za-z2-9\-]*)\((\d)-(\d*\))',
                    lambda m: f"{m.group(2)}-{m.group(3)}({m.group(1)}{m.group(4)}-{m.group(5)}" if m.group(2) in 'DL' else f"{m.group(3)}({m.group(1)}{m.group(4)}-{m.group(5)}", glycan)
    glycan = re.sub(r'([abx\?])([DLX\?])([A-Z1-9][A-Za-z2-9\-]*)\((\d)',
                    lambda m: f"{m.group(2)}-{m.group(3)}({m.group(1)}{m.group(4)}" if m.group(2) in 'DL' else f"{m.group(3)}({m.group(1)}{m.group(4)}", glycan)  # for repeats
    glycan = multireplace(glycan, COMMON_ENANTIOMER)
    # Anomeric indicator placed before monosaccharide (e.g., "bGal14GlcNAc")
    glycan = re.sub(r'(?<![A-Za-z])([ab])([A-Z][A-Za-z5]*)(\d)(\d*)', r'\2\1-\4', glycan)
    # Anomeric indicator placed behind monosaccharide (e.g., "Galb14GlcNAc")
    glycan = re.sub(r'([A-Z][A-Za-z5]*)([ab])([1-2])(\d)', r'\1\2\3-\4', glycan)
    # Canonicalize usage of brackets and parentheses
    if bool(re.search(r'\([A-Zd3-9]', glycan)) and not bool(re.search(r'\([ab?]|\(\d+-', glycan)):
        glycan = glycan.replace('(', '[').replace(')', ']')
    # Canonicalize linkage uncertainty
    # Open linkages with anomeric config specified (e.g., "Mana-")
    glycan = re.sub(r'([A-Z][a-z]*)([a-b])\-(?=[A-Z])', r'\1\g<2>1-?', glycan)
    # Open linkages (e.g., "c-")
    glycan = re.sub(r'([a-np-z])\-([A-Z][^\-])', r'\1?1-?\2', glycan)
    glycan = re.sub(r'(?<![A-Za-z\d])((?:[DL]-)?[A-Za-z\d]*[A-Zo\d])-(?=((?:[DL]-)?[A-Z][A-Za-z\d]*)(?![A-Za-z\d]))', lambda m: f'{m.group(1)}?1-?' if is_residue(m.group(1)) and is_residue(m.group(2)) else m.group(), glycan)  # the same behind a residue that ends in a capital, a digit, or an o: GlcA-GlcNAc, IdoA2S-GlcNS6S, Kdo-Kdo
    # Open linkages2 (e.g., "1-")
    glycan = re.sub(r'([1-2])\-(\))', r'\1-?\2', glycan)
    # Missing linkages (e.g., "c)")
    glycan = re.sub(r'(?<![hirH])(?<!Al)(?<!hp)([a-b])([\(\)])', r'\1?1-?\2', glycan)
    # Open linkages in front of branches (e.g., "1-[")
    glycan = re.sub(r'([0-9])\-([\[\]])', r'\1-?\2', glycan)
    # Open linkages in front of branches (with missing information) (e.g., "c-[")
    glycan = re.sub(r'([a-zA-Z])\-([\[\]])', r'\1?1-?\2', glycan)
    # Branches without linkages (e.g., "[GalGlcNAc]")
    glycan = re.sub(r'(\[[a-zA-Z]+)(\])', r'\1?1-?\2', glycan)
    # Missing linkages in front of branches (e.g., "c[G")
    glycan = re.sub(r'([a-z])(\[[A-Z])', r'\1?1-?\2', glycan)
    # Missing anomer info (e.g., "(1")
    glycan = re.sub(r'(?<!-ol)(\()([1-2])', r'\1?\2', glycan)  # an alditol has no anomeric carbon, so Rib-ol(1-5) stays
    # Missing starting carbon (e.g., "b-4")
    glycan = re.sub(r'(a|b|\?)-(\d)', r'\g<1>1-\2', glycan)
    # If still no '-' in glycan, assume 'a3' type of linkage denomination; an a/b that ends a lib residue (Rib1N5PP-ol) or sits in a lib glycoletter (GlcNAcA3NFoAla6N) is no anomer
    in_residue = lambda m: ((w := re.search(r'[A-Z][A-Za-z]*$', m.string[:m.start() + 1])) and w.group() in lib) or re.search(r'[^()\[\]{}]*$', m.string[:m.start()]).group() + re.match(r'[^()\[\]{}]*', m.string[m.start():]).group() in lib
    if '-' not in glycan or any(not in_residue(m) for m in re.finditer(r'(?<![hr])[ab][123456](?![\-PA])', glycan)):
        # Check whether linkages are recorded as b1 or as a3
        if bool(re.search(r"^[^2-6]*1?[^2-6]*$", glycan)):
            glycan = re.sub(r'(a|b)(\d)(?!\-)', lambda m: m.group() if in_residue(m) else f'{m.group(1)}{m.group(2)}-?', glycan)
        else:
            glycan = re.sub(r'(?<![hr])(a|b)(\d)(?!\-)', lambda m: m.group() if in_residue(m) else f'{m.group(1)}1-{m.group(2)}', glycan)
    # Introduce parentheses for linkages
    if '(' not in glycan and len(glycan) > 6:
        for k in range(1, glycan.count('-')+1):
            idx = find_nth(glycan, '-', k)
            if idx + 1 == len(glycan):  # trailing open linkage, as in Galb1-4GlcNAcb1-
                break
            if glycan[idx + 1:].startswith('Anhydro-'):  # the dash of an anhydro prefix (1,5-Anhydro-Hex) is no linkage
                continue
            if (glycan[idx - 1].isnumeric()) and (glycan[idx + 1].isnumeric() or glycan[idx + 1] == '?'):
                end = idx + 2 + len(re.match(r'(?:/[\d?])*', glycan[
                    idx + 2:]).group())  # keep multi-position acceptors such as 2-3/6 whole
                glycan = f'{glycan[:idx - 2]}({glycan[idx - 2:end]}){glycan[end:]}'
            elif (glycan[idx - 1].isnumeric()) and bool(re.search(r'[A-Z]', glycan[idx + 1])):
                glycan = f'{glycan[:idx - 2]}({glycan[idx - 2:idx + 1]}?){glycan[idx + 1:]}'
    glycan = re.sub(r'([A-Za-z0-9])([ab])([12])-([\d?]+(?:/[\d?]+)*)', r'\1(\2\3-\4)',
                    glycan)  # Wrap bare specified linkages (e.g., Neu5Aca2-6) left naked when other parens disabled the block above
    glycan = re.sub(r'(?<=[A-Za-z])([abx?])([12])-$', r'(\1\2-?)',
                    glycan)  # a bare trailing open linkage stays open like the parenthesized one: GlcNAcb1- to GlcNAc(b1-?)
    # Canonicalize reducing end
    if bool(re.search(r'[a-z]ol', glycan)):
        glycan = glycan[:-2] if 'Glcol' not in glycan else f'{glycan[:-2]}-ol'
    tail = glycan[max(glycan.rfind(')'), glycan.rfind(']')) + 1:]
    if len(glycan) > 1 and glycan[-1] in 'ab' and not any(tail[i:] in lib for i in range(len(tail) - 1)) and not re.search(r'(?:(?<=[\dNOa-z])Hb|Ala|Gra|Dhpa)$', tail):  # a reducing end outside lib may end in a substituent (Qui4NHb, Qui4NAlaHb, Fuc3NAla), not in its anomer
        glycan = glycan[:-1]
    # Remove anomeric and steric indicators at reducing end
    csdb_aglycone = bool(re.search(r'\)x[DLX?][A-Z][A-Za-z0-9]*\??$', glycan))  # CSDB marks a reducing-end aglycone (xDSer, xXMyricetin) by its missing anomer, whatever atom it is linked through
    if '(' in glycan and bool(re.search(r'[\)\]]([abx\?][DLX\?][A-Z][A-Za-z5]*)', glycan)):
        glycan = re.sub(r'([\)\]])([abx\?][DLX\?])([A-Z][A-Za-z5]*)', r'\1\3', glycan)
    glycan = re.sub(r'\)[ab]-([DL]-[A-Z])', r')\1', glycan)
    glycan = re.sub(r'^[abx\?][DLX\?]-?(?=[A-Z])', '', glycan)  # Bare monosaccharide reducing-end prefix
    glycan = re.sub(r'([A-Z][A-Za-z0-9/-]*)\?$', r'\1', glycan)  # Strip bare anomeric ? at reducing end
    # Handle modifications
    if '%' in glycan:
        glycan = re.sub(r'(-%P)+', lambda m: '-' + 'P' * m.group().count('P'), glycan)  # -%P-%P- to -PP- (pyrophosphate)
        glycan = re.sub(r'\d{,2}%', '', glycan)  # [50%Ac(a1-2)] into [Ac(a1-2)]
    glycan = re.sub(r'\[((?:[^,\[\]]+,)+[^,\[\]]+)\]([abx\?]?[DLX\?]?-?[A-Z][A-Za-z]*)',
                    # Expand CSDB multi-mod brackets before comma-splitting
                    lambda m: m.group(0) if not re.search(r'(?:^|,)(?:[SP]-\d|(?:Ac|Gc|Me)\(|[abx?][DLX?]\w+\?\()',
                                                          m.group(1)) else
                    (lambda ps, mo: ''.join(
                        f'[{_CSDB_N_TO_NAC.sub("NAc", _CSDB_AC_12.sub("", p), count = 1)}]' if _CSDB_AC_12.match(p) else f'[{p}]'
                        for p in ps if not re.fullmatch(
                            r'[SP]-\d\)?|(?:Ac|Gc|Me)\(\??1?-?\d\)|[abx?][DLX?][A-Z][A-Za-z]*\??\(\??1?-?\d\)', p))
                                    + (re.sub(r'N$', 'NAc', mo) if any(
                        re.fullmatch(r'Ac\(\??1-2\)', p) for p in ps) else mo)
                                    + ''.join(f'{p}{t}' for p, t in sorted(
                        [(int(s.group(2)), s.group(1)) for p in ps for s in [re.fullmatch(r'([SP])-(\d)\)?', p)] if s]
                        + [(int(s.group(2)), s.group(1)) for p in ps for s in
                           [re.fullmatch(r'(Ac|Gc|Me)\(\??1?-?(\d)\)', p)] if s and not re.fullmatch(r'Ac\(\??1-2\)', p)]
                        + [(int(s.group(2)), s.group(1)) for p in ps for s in
                           [re.fullmatch(r'[abx?][DLX?]([A-Z][A-Za-z]*)\??\(\??1?-?(\d)\)', p)] if s]
                    )))(m.group(1).split(','), m.group(2)), glycan)
    glycan = re.sub(r'(?<!\d),(?!\d)', '][', glycan)  # Replace only commas not flanked by digits
    if 'S-' in glycan or 'P-' in glycan:
        glycan = re.sub(r'(?<![A-Za-z0-9\-%])\[?([SP]-\d)\)\]?', r'[\1]', glycan)  # [S-3)] or S-2) to [S-3]
    glycan = re.sub(r'(\[?)<<([A-Za-z0-9]+)\(([ab\?]?)(\d+)-([\d\?]+)\)\|\2\([ab\?]?\d+-([\d\?]+)\)>>(\]?)([A-Z][a-z]*)?',
                    lambda m: (
                        f"{m.group(8)}{'/'.join(sorted([m.group(5), m.group(6)], key = lambda x: int(x) if x.isdigit() else 0))}{m.group(2)}"
                        if m.group(1) else
                        f"{m.group(2)}({m.group(3)}{m.group(4)}-{'/'.join(sorted([m.group(5), m.group(6)], key = int))})"),
                    glycan)  # <<Rha(a1-3)|Rha(a1-4)>> to Rha(a1-3/4); [<<Ac(1-8)|Ac(1-7)>>]Kdo to Kdo7/8Ac
    glycan = re.sub(r'(\[|\)|\]|^)([1-9]?[SP])(?!en)([A-Z][A-Za-z]*)', r'\1\3\2', glycan)  # SGalNAc to GalNAcS
    old_glycan = ""
    while glycan != old_glycan:
        old_glycan = glycan
        glycan = re.sub(r'(Ac|Gc)\(\??\d+-5\)(?:\[([^\]]*)\])?(Neu)',
                        lambda m: f"{m.group(2) or ''}{m.group(3)}5{m.group(1)}" if m.group(
                            2) else f"{m.group(3)}5{m.group(1)}",
                        glycan)  # Gc(?1-5)Neu to Neu5Gc
        glycan = re.sub(r'\[([^]^-]+\([x?]?\d+-([\d\?]+)\))\]([A-Z][A-Za-z1-9]*)',
                        lambda m: (lambda mod: f"{m.group(3)}{m.group(2)}{mod}" if (
                                not is_residue(mod) and '/' not in mod and m.group(1).count(
                            '(') == 1) else f"[{m.group(1)}]{m.group(3)}")(
                            re.sub(r'^[abx?][DLX?]', '', m.group(1).split('(')[0]).rstrip('?')),
                        glycan)  # [Ac(?1-3)]Fruf to Fruf3Ac
        glycan = re.sub(
            r'(?:(?<=[\)\]\}])|^)([A-Z][a-z]{0,3})(?:\(\??\d+-([\d\?]+)\)|-(\d)\))((?:[DL]-)?[A-Z][A-Za-z1-9]*)',
            lambda m: m.group(0) if is_residue(m.group(1)) else f"{m.group(4)}{m.group(2) or m.group(3)}{m.group(1)}",
            glycan)  # Ac(?1-5)Neu to Neu5Ac; S-3)GlcA to GlcA3S
    glycan = re.sub(r'\[([A-Za-z0-9]+)\(\?(\d+)-(\d+)\)([DL]-)?([A-Za-z0-9]+)',
                    lambda m: f"[{m.group(4) or ''}{m.group(5)}{m.group(3)}{m.group(1)}" if not is_residue(m.group(1)) else f"[{m.group(1)}(?{m.group(2)}-{m.group(3)}){m.group(4) or ''}{m.group(5)}",
                    glycan)  # [Ac(?1-2)D-Rha to [D-Rha2Ac
    glycan = re.sub(r'\[([SP])-(\d)\]', r'[\2\1]', glycan)  # [S-6] to [6S]
    glycan = re.sub(r'\[([1-9][SP])\]\[([1-9][SP])\]([A-Z][^\(^\[]+)',
                    lambda m: f"{m.group(3)}{min(m.group(1), m.group(2))}{max(m.group(1), m.group(2))}",
                    glycan)  # [6S][4S]Gal to Gal4S6S
    glycan = re.sub(r'\[(?:[abxlX\?DL]{0,3})-?([A-Z][a-z]+)\??([A-Z])?\([abx\?]?\d+-(P{1,2}|S)-(\d+)\)\]([A-Z][A-Za-z1-9]*)',
                    r'\5\4\3\1\2', glycan)  # [xXEtN(1-P-6)]GlcNAc to GlcNAc6PEtN, [lDGroA(2-P-6)]Glc to Glc6PGroA
    glycan = re.sub(r'(?<!-)\?([A-Z])', r'O\1', glycan)  # Kdo?Ac to KdoOAc
    glycan = re.sub(r'\[([1-9][SP])\]([A-Z0-9][^\(\[]+)', r'\2\1', glycan)  # [S]Gal to GalS
    glycan = re.sub(r'(\)|\]|^)([1-9]?[SP])([A-Z][^\(^\[]+)', r'\1\3\2', glycan)  # )SGal to )GalS
    glycan = re.sub(r'(\-ol)([0-9]?[SP])', r'\2\1', glycan)  # Gal-olS to GalS-ol
    if 'S-' in glycan or 'P-' in glycan:
        glycan = re.sub(r'([1-9]?[SP])-([A-Za-n]+)', r'\2\1', glycan)  # S-Gal to GalS
    # Handle malformed things like Gal-GlcNAc in an otherwise properly formatted string
    glycan = re.sub(r'([a-zA-Z])\?', r'\1(?', glycan)
    glycan = re.sub(r'(~\([c-z])([1-2])-', r'\1(?\2-', glycan)
    glycan = re.sub(r'-([\?2-9])([A-Z])', r'-\1)\2', glycan)
    glycan = re.sub(r'([\?2-9])([\[\]])', r'\1)\2', glycan)
    glycan = re.sub(r'(\d)O(?=Me|Ac|Lac|S(?![c-z])|P(?![c-z]|[MN]P))', r'\1', glycan)  # Glc1OMe to Glc1Me, Gal3OS to Gal3S; an aglycone (Glc1OSer) keeps its O
    # Floating bits
    if '+' in glycan:
        prefix = glycan[:glycan.index('+')]
        if prefix == 'S':
            glycan = glycan.replace('S+', 'OS+')
        elif '-' not in prefix:
            glycan = glycan.replace('+', '(?1-?)+')
        glycan = '{'+glycan.replace('+', '}')
    glycan = re.sub(r'(?<!\d)(?<!Et)N2Ac(?=[^a-z]|$)', 'NAc', glycan)  # GlcN2Ac is GlcNAc, but the N of a 1N glycosylamine (Bac1N2Ac4Ac) or an ethanolamine (Glc1EtN2Ac) is not the 2-amino group
    glycan = re.sub(r'(?:[ab])?-+$', '', glycan)  # Remove endings like Glcb-
    glycan = sanitize_iupac(glycan)
    glycan = re.sub(r'(?<![^()\[\]{}])([^()\[\]{}]*5[AG]c)\((?:\?|a)(1)?', lambda m: m.group() if re.search(r'[A-Z][a-z]{2}f', m.group(1)) else f"{m.group(1)}(a{'2' if m.group(2) else ''}",
                    glycan)  # Neu5Ac(?1- to Neu5Ac(a2-, but a furanose's 5-O-acyl, as in Araf2Ac3Ac5Ac(a1-6), keeps its C1
    if delta_ua:
        glycan = re.sub(r'(L-4dThrHexA4en[^()\[\]{}]*\()[ab?](?=1-)', r'\1a', glycan)  # elimination leaves C1 as it was in b-D-GlcA or a-L-IdoA, and that carbon is alpha in the L-threo name, whatever anomer was written
    glycan = multireplace(_sia_onto_neu(glycan), _POST_PROCESS)
    # Assume every unknown "monosaccharide" at the reducing end is a modification and glue it to the preceding monosaccharide
    glycan = re.sub(r'\(([ab\?])([1-2])-([\d\?]+)\)([A-Z][A-Za-z]*)$',
                    lambda m: f'{m.group(2)}{m.group(4)}' if not is_residue(m.group(4)) and (
                        m.group(3) in ('1', '?') or csdb_aglycone) else m.group(), glycan)  # an aglycone hangs off position 1 or an unknown one; an unknown residue on a ring carbon (Gal(b1-4)Glx) is a residue, kept for the error that names it
    if '-P-' in glycan or '-S-' in glycan:
        glycan = re.sub(r'([\w-]+?)(-ol)?\(([ab?]?)(\d+)-([PS])-(\d+)\)',
                        lambda m: f"{m.group(1)}{m.group(4)}{m.group(5)}{m.group(2) or ''}({m.group(3)}{m.group(4)}-{m.group(6)})",
                        glycan)  # Rha(a1-P-4) into Rha1P(a1-4), Rib-ol(1-P-5) into Rib1P-ol(1-5)
    glycan = re.sub(r'[^()\[\]{}]+', lambda t: s if (s := re.sub(r'[A-Z][A-Za-z0-9]+', _sort_mono_mods, t.group())) in lib or t.group() not in lib else t.group(), glycan)  # Sort modifications: ManNA3Ac1Ac to ManAN1Ac3Ac, but never turn a lib residue (also a prefixed one like D-Rha4NLac) into a non-lib one
    glycan, repeat = transform_repeat_glycan(glycan)
    glycan = re.sub(r"n\=[\d\?\-]+\/", "", glycan)  # Strip out internal repeats such as n=?/
    glycan = re.sub(r"(?<=[\)\]\d])\/([A-Z])", r"\1", glycan)  # Strip out any remaining / from internal repeats
    if glycan.count('[') != glycan.count(']'):  # before the graph round trip, which drops a stray bracket and returns a valid glycan of the wrong topology
        raise ValueError(f"Mismatching brackets in formatted glycan string: {glycan}")
    if glycan.count('(') != glycan.count(')'):  # a linkage left open ('Gal(b1-3') or a stray ')' passed through unchanged, into tables, exports, and annotations
        raise ValueError(f"Mismatching parentheses in formatted glycan string: {glycan}")
    # Canonicalize branch ordering
    if '[' in glycan and not glycan.startswith('[') and ']' in glycan and not (repeat or csdb_repeat):
        from glycowork.motif.graph import _descendants, _glycan_graph, graph_to_string
        if '^' not in glycan:
            g, clash = _glycan_graph.__wrapped__(glycan), {}
            for n in g:  # one acceptor position takes one child; sanitize_iupac only sees a branch next to its main chain, so sibling branches that only meet after reordering are caught here, else a second pass would make them uncertain
                pos = [(c, g.nodes[c]['string_labels'].rpartition('-')) for c in g.succ[n]]
                for c, (donor, _, acc) in pos:
                    if acc.isdigit() and sum(a == acc for _, (_, _, a) in pos) > 1:
                        clash[c] = f"{donor}-?"
            if clash:
                g = _glycan_graph.__wrapped__(multireplace(_sia_onto_neu(graph_to_string(g.with_attr('string_labels', clash))), _POST_PROCESS))  # a sialic acid made uncertain here takes the a2-3/6 (a2-8 on Neu) default a second pass would give it, and may then sort elsewhere
            for n in sorted(g) if '/' in glycan else ():  # identical arms that share as many open positions take one each: Man(a1-3/6)[Man(a1-3/6)]Man is Man(a1-3)[Man(a1-6)]Man; inner residues first, as their arms can make outer ones identical
                arms = {}
                for c in g.succ[n]:
                    arms.setdefault(g.nodes[c]['string_labels'], []).append(c)
                for link, cs in arms.items():
                    donor, _, acc = link.rpartition('-')
                    if 1 < len(cs) == len(free := acc.split('/')) and link != 'a2-3/6' and not any(a.rpartition('-')[2] in free for a in arms) and len({graph_to_string(g.subgraph(_descendants(g, c))) for c in cs}) == 1:  # a2-3/6 is the default for a sialic acid of unknown position, no evidence for one on each
                        g = g.with_attr('string_labels', {c: f"{donor}-{p}" for c, p in zip(cs, free)})
            glycan = graph_to_string(g)
        elif (cut := glycan.rfind('}') + 1) and '[' in glycan[cut:]:
            glycan = glycan[:cut] + graph_to_string(_glycan_graph.__wrapped__(glycan[cut:]))
    if '{' in glycan:
        if '^' in glycan:
            from glycowork.motif.graph import _glycan_graph, graph_to_string
            for bit in [b for b in re.findall(r'\{.*?\}', glycan) if '^' in b]:
                alts = sorted((graph_to_string(_glycan_graph.__wrapped__(a)) for a in bit[1:-1].split('|')),
                              key = lambda a: (not (p := re.search(r'\^\([ab?][12]-([\d?/]+)\)', a).group(1)).isdigit(),
                                               int(p) if p.isdigit() else 99, a))
                glycan = glycan.replace(bit, '{' + '|'.join(alts) + '}')
        floating_bits = re.findall(r'\{.*?\}', glycan)
        stripped = {x: parse_floating_bit(x[1:-1])[0] for x in floating_bits}
        sorted_floating_bits = ''.join(sorted(floating_bits, key = lambda x: (-stripped[x].count('('), (
            2 if not (
                e := (re.findall(r'-([\d?/]+)\)', stripped[x]) or ['?'])[-1]) or '?' in e else 1 if '/' in e else 0),
                                                                              int(re.match(r'\d+', e).group()) if e[
                                                                                  0].isdigit() else 99, x)))
        glycan = sorted_floating_bits + glycan[glycan.rfind('}') + 1:]
    glycan = re.sub(r'[A-Z][A-Za-z0-9]*(?:/[A-Z][A-Za-z0-9]*)+', lambda m: '/'.join(sorted(m.group().split('/'))),
                    glycan)
    return glycan


def rescue_compositions(func: Callable  # Function to wrap, taking its composition as first parameter
                        ) -> Callable:  # Wrapped function handling composition format issues
    "Decorator for handling malformed glycan compositions"
    name = next(iter(inspect.signature(func).parameters))

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # Every decorated function takes its composition first, positionally or by name; other string arguments (mass_value, glycan_class, ...) are never compositions
            x = args[0] if args else kwargs.get(name)
            if not isinstance(x, str):
                raise
            try:
                rescued = canonicalize_composition(x)
            except ValueError:
                raise e from None
        return func(rescued, *args[1:], **kwargs) if args else func(**kwargs | {
            name: rescued})  # outside the except, so a remaining error is not chained onto the one that was rescued

    return wrapper


def equal_repeats(r1: str, # First glycan sequence
                  r2: str # Second glycan sequence
                  ) -> bool: # True if repeats are shifted versions
    "Check whether two repeat units could stem from the same repeating structure"
    if r1 == r2:
        return True
    r1_long = r1[:r1.rindex(')') + 1] * 2
    return r2 in r1_long


def infer_features_from_composition(comp: dict[str, int] # Composition dictionary of monosaccharide:count
                                    ) -> dict[str, int]: # Dictionary of features and presence/absence
    "Extract higher-order N-glycan features from a composition, approximating the structural definitions of process_for_glycoshift"
    hexose, hexnac = comp.get('H', 0) + comp.get('Hex', 0), comp.get('N', 0) + comp.get('HexNAc', 0)
    hybrid = int(hexnac == 3 and hexose > 4)  # one GlcNAc antenna next to a mannosylated arm, e.g., H5N3; complex glycans need no extra mannose and high-mannose ones have no antenna
    return {'complex': int(hexnac > 2 and not hybrid), 'high_Man': int(hexnac < 3), 'hybrid': hybrid, 'antennary_Fuc': int(comp.get('dHex', 0) + comp.get('F', 0) > 1)}


@rescue_compositions
def parse_glycoform(glycoform: str | dict[str, int], # Composition in H5N4F1A2 format or dict
                    glycan_features: list[str] = ['H', 'N', 'A', 'F', 'G'], # Features to extract
                    glycan_class: str = 'N' # Glycan class of the glycoform; the N-glycan type features of infer_features_from_composition (complex, high_Man, hybrid, antennary_Fuc) are only added for 'N'
                    ) -> dict[str, int]: # Dictionary of feature counts
    "Convert composition like H5N4F1A2 into monosaccharide counts"
    if isinstance(glycoform, str) and not re.fullmatch(r'(?:[HNAFG]\d+)+', glycoform):
        glycoform = canonicalize_composition(glycoform)
    if isinstance(glycoform, dict):
        if not any(f in glycoform.keys() for f in glycan_features):
            # a sialic acid of known linkage (from a linkage-specific derivatization) counts as its residue
            mapping, folded = {'Hex': 'H', 'HexNAc': 'N', 'dHex': 'F', 'Neu5Ac': 'A', 'Neu5Gc': 'G', 'Neu5Ac_a2-6': 'A', 'Neu5Ac_a2-3': 'A', 'Neu5Gc_a2-6': 'G', 'Neu5Gc_a2-3': 'G'}, {}
            for k, v in glycoform.items():
                folded[mapping.get(k, k)] = folded.get(mapping.get(k, k), 0) + v
            glycoform = folded
        components = {k: glycoform.get(k, 0) for k in glycan_features}
        return components | (infer_features_from_composition(components) if glycan_class == 'N' else {})
    components = {c: 0 for c in glycan_features}
    matches = re.finditer(r'([HNAFG])(\d+)', glycoform)
    for match in matches:
        components[match.group(1)] = int(match.group(2))
    return components | (infer_features_from_composition(components) if glycan_class == 'N' else {})  # the composition rules are N-glycan rules: an O-glycan N2F1 would be high_Man, H1N4 complex


def split_glycoform_id(label: str # Glycoproteomics row label protein_site_glycan, e.g., 'P02763_33_H5N2', 'P02763_31+40_H10N8' (joint site), 'O43866_226/229_H4N5' (ambiguous site), or a per-glycosite motif from quantify_motifs, e.g., 'P01857_180_Terminal_LacNAc_type2'
                       ) -> tuple[str, str]: # (glycosite as protein_site, glycan or motif); a label without a numeric site field is split at its last underscore
    "Splits a glycoform or per-glycosite motif label into its glycosite and its glycan or motif, keeping underscores of accessions and motif names where they belong"
    if m := GLYCOFORM_ID.fullmatch(str(label)):
        return m[1], m[2]
    head, _, tail = str(label).rpartition('_')
    return head, tail


def process_for_glycoshift(df: pd.DataFrame, # Dataset with protein_site_composition or protein_site_glycan index
                           glycan_class: str = 'N' # Glycan class of the glycoforms; N-glycan type features (complex, high_Man, hybrid, core/antennary fucose, bisecting) are only derived for 'N'
                           ) -> tuple[pd.DataFrame, list[str]]: # (Modified dataset with new columns for protein_site, composition, and composition counts, glycan features)
    "Extract and format compositions in glycoproteomics dataset, deriving glycan features from the structure wherever one is given"
    from glycowork.motif.graph import subgraph_isomorphism
    from glycowork.motif.tokenization import glycan_to_composition
    df = df.copy()
    df['Glycosite'] = [str(k).rpartition('_')[0] for k in df.index]
    tails, seqs = [str(k).rpartition('_')[-1] for k in df.index], None
    if '(' in tails[0] and not is_composition(tails[0]):  # has to be tested before the bracket branch, since any branched IUPAC string contains '['
        if bad := [t for t in tails if '(' not in t]:
            raise ValueError(f"Index mixes sequences with non-sequences ({bad[:3]}); the branch is chosen once for the whole frame, so split it by index type or reduce every row to its composition first.")
        seqs = tails
        df['Glycoform'] = [glycan_to_composition(s) for s in seqs]
        glycan_features = sorted(set(unwrap([list(c.keys()) for c in df.Glycoform])))
    elif '[' in tails[0]:
        comps = ['[' + t.split('[')[1] for t in tails]
        comps = [list(map(int, re.findall(r'\d+', s))) for s in comps]
        df['Glycoform'] = [f'H{c[0]}N{c[1]}F{c[3]}A{c[2]}' for c in comps]
        glycan_features = ['H', 'N', 'A', 'F', 'G']
    else:
        df['Glycoform'] = [canonicalize_composition(t) for t in tails]
        glycan_features = sorted(set(unwrap([list(c.keys()) for c in df.Glycoform])))
    org_cols = df.columns.tolist()
    df = pd.concat([df, pd.DataFrame([parse_glycoform(g, glycan_features = glycan_features, glycan_class = glycan_class) for g in df['Glycoform']], index = df.index)], axis = 1)  # positional, so a duplicated index does not multiply rows
    if seqs is not None and glycan_class == 'N':
        # the composition heuristics are only a stand-in for these, and core versus antennary fucose has no composition-level expression at all
        ant = [subgraph_isomorphism(s, 'GlcNAc(b1-2)Man') for s in seqs]
        arm = [subgraph_isomorphism(s, 'Man(a1-?)Man(a1-?)Man') for s in seqs]
        core_f = [subgraph_isomorphism(s, 'Fuc(a1-6)GlcNAc') for s in seqs]
        df['high_Man'] = [int(not a) for a in ant]
        df['hybrid'] = [int(a and m) for a, m in zip(ant, arm)]
        df['complex'] = [int(a and not m) for a, m in zip(ant, arm)]
        df['core_Fuc'] = [int(c) for c in core_f]
        df['antennary_Fuc'] = [max(0, c.get('dHex', 0) - int(f)) for c, f in zip(df.Glycoform, core_f)]
        df['bisecting'] = [int(subgraph_isomorphism(s, 'GlcNAc(b1-4)Man(b1-4)')) for s in seqs]
    return df, [c for c in df.columns if c not in org_cols]


def is_composition(s: str # Either glycan or composition string
                   ) -> bool: # Whether the input is a composition
    "Checks whether a string is a composition (H5N4F1A2, Hex5HexNAc4, HexNAc(4)Hex(5), {Hex:5; HexNAc:4}) rather than a glycan sequence"
    s = re.sub(r'\([+-](?:[A-Z][a-z]?\d*)+\)\d+', '', _COMP_ADDUCT.sub('', _COMP_MASS_SUFFIX.sub('', str(s)))).strip()  # formula keys as canonicalize_composition writes them, H3N1A3(-H2O)1
    return bool(s and ((s.replace(' ', '').isalnum() and s[-1].isdigit()) or _COMP_TABLE_FORM.fullmatch(s)))


@lru_cache(maxsize = None)
def _taxonomy(species: str # Species name as in df_species
              ) -> tuple[tuple[str, str], ...]: # (rank, taxon) pairs of its first df_species record
    "Cached taxonomy lookup, since matching a species against every df_species record costs milliseconds"
    hits = loader.df_species[loader.df_species['Species'] == species]
    if hits.empty:
        raise ValueError(f"'{species}' is not in df_species; use its binomial name, such as 'Homo_sapiens'.")
    return tuple(hits.iloc[0, 2:9].to_dict().items())


def max_specify_glycan(glycan: str, # Glycan in IUPAC-condensed nomenclature
                       species: str = "Homo_sapiens" # Species for biosynthetic inferences
                       ) -> str: # Maximally inferred glycan string
    "Infers sequence ambiguities/uncertainties via biosynthetic invariances"
    tax = dict(_taxonomy(species.replace(' ', '_')))
    if glycan.endswith("GlcNAc(b1-?)GlcNAc"):
        glycan = glycan.removesuffix("(b1-?)GlcNAc") + "(b1-4)GlcNAc"  # only the core chitobiose, not a GlcNAc-GlcNAc elsewhere
    if tax['Kingdom'] == 'Animalia':
        glycan = re.sub(r"dHex(?!NAc)", "Fuc", glycan).replace("Gal(b1-?)GlcNAc", "Gal(b1-3/4)GlcNAc").replace("Fuc(a1-?)[Gal(b1-?)]", "Fuc(a1-3/4)[Gal(b1-3/4)]").replace("Man(a1-?)Man", "Man(a1-2/3/6)Man")
    if "GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc" in glycan:
        glycan = glycan.replace("GlcNAc(b1-4)[Fuc(a1-?)]GlcNAc", "GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc" if tax['Class'] == 'Mammalia' else "GlcNAc(b1-4)[Fuc(a1-3/6)]GlcNAc")
    for old, new in [("Neu5Ac(a2-?)Neu5Ac", "Neu5Ac(a2-8)Neu5Ac"), ("Neu5Ac(a2-?)", "Neu5Ac(a2-3/6)"), ("Neu5Gc(a2-?)Neu5Gc", "Neu5Gc(a2-8)Neu5Gc"), ("Neu5Gc(a2-?)", "Neu5Gc(a2-3/6)"),
                     ("Fuc(a1-?)GlcNAc", "Fuc(a1-3/4)GlcNAc"), ("Fuc(a1-?)]GlcNAc", "Fuc(a1-3/4)]GlcNAc"), ("Fuc(a1-?)Gal(", "Fuc(a1-2)Gal("), ("GalOS", "Gal3/6S"), ("GlcNAcOS", "GlcNAc6S")]:
        glycan = glycan.replace(old, new)
    return glycan
