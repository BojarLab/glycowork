# Changelog

## [1.13.0]
- The desktop app adjusts comparisons for the samples' variables (`~ group + C(day)`), reads sample tables, and tests trends over time (ca0bfa6)
- Bumped `viscose` requirement to `0.4.6` (d9df091)

### motif
#### processing
##### Added ✨
- `canonicalize_iupac` reads the unsaturated uronate of lyase products written as `ΔUA`, `ΔHexA`, or `dUA` (`ΔUA2S-GlcNS6S` is `L-4dThrHexA4en2S(a1-?)GlcNS6S`) (9890212)

##### Changed 🔄
- `canonicalize_iupac` gives identical arms with the same open positions one each (`Man(a1-3/6)[Man(a1-3/6)]Man` is `Man(a1-3)[Man(a1-6)]Man`) (72f2430)
- Xylulose is `Xul`, as IUPAC and CSDB write it (was `Xlu`, which `canonicalize_iupac` still reads) ()

##### Fixed 🐛
- `PDB_TO_IUPAC` maps furanose residue codes to furanoses and D-arabinose codes to `D-Ara` (`0AD` is `D-Araf(a`) (c4e0d93)
- `PDB_TO_IUPAC` maps `WOA` to `GalA(a` (was `GalA(b`) and adds the 17 reducing-end GLYCAM codes of GlycoShape's current downloads (`ZaD`, `5AU`, `3BC`, `8SB`, and monosaccharide codes such as `0SB` and `0CD`), so glycontact annotates their structures (1bf6a0e)
- `max_specify_glycan` keeps `dHexNAc` instead of turning it into `FucNAc` in animals (f806ac8)
- `glycan_to_smiles` builds alditols linked from their last carbon (`Rib5P-ol(5-1)Rib5P-ol`) (2d50c6b)
- `glycan_to_smiles` builds a group that may sit on several positions (`Gal3/6S(b1-4)GlcNAc`) on the first open one, as it does for linkages; `strict = True` refuses it (83219d9)
- `smiles_to_iupac` reads reducing ends drawn as open chains, as in ChEBI and PubChem (`O=C[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO` is `Glc`) (a266319)
- `smiles_to_iupac` names a non-reducing sugar the same from every atom order, sucrose as `Fruf(b2-1)Glc` (a266319)
- `canonicalize_iupac` gives sucrose its IUPAC order, `Fruf(b2-1)Glc` (a266319)
- `canonicalize_iupac` refuses SMILES of open chains that are no glycan instead of garbling them (`O=CC(O)CO`) (a266319)
- `smiles_to_iupac` reads sugars on PEG linkers and peptides, threonine included (a266319)
- `smiles_to_iupac` reads arabinitol without a tag on C3, and names deoxyribose, fuculose, and KDG (a266319)
- `glycan_to_smiles`, `glycan_to_mass`, and `get_formula` know `Psif`, `Sorf`, and `Tagf` (a266319)
- `glycan_to_smiles`, `smiles_to_iupac`, `glycan_to_mass`, and `get_formula` read `GroA` as glyceric acid (`Glc2GroA`, `ManNAc4PGroA`, `GalNAc3PGroAN`), not as glycerol on a uronic acid ()
- `glycan_to_smiles`, `glycan_to_mass`, and `get_formula` know uronic acids amidated with Ala, Ser, Thr, Lys, Glu, or Gly (`GalA6Ala`, `GlcALys`), and amino acids on a numbered amine (`GalN2Ala`); `smiles_to_iupac` reads the amides (`GalA6Ala`, was `GalA6NLac`) ()
- `glycan_to_smiles`, `smiles_to_iupac`, `glycan_to_mass`, and `get_formula` read `GroA` as glyceric acid (`Glc2GroA`, `ManNAc4PGroA`, `GalNAc3PGroAN`), not as glycerol on a uronic acid (c8fb2e6)
- `wurcs_to_iupac` and `glycoct_to_iupac` choose the reducing end of non-reducing sugars as `smiles_to_iupac` does (1-kestose is `Fruf(b2-1)Fruf(b2-1)Glc`) (a266319)
- `wurcs_to_iupac` refuses sulfur, peroxide, and carbonate bridges instead of garbling them (a266319)
- `canonicalize_iupac` keeps rare residues at the reducing end (`Glc(a1-1)Talf`, was `Glc1Talf`) (a266319)
- `canonicalize_iupac` keeps branches of rare residues with an open anomer (`[3d6dHex(?1-3)]Man`, was `Man33d6dHex`) (a266319)
- `wurcs_to_iupac` reads phosphate bridges with open positions (`GalOP(?1-?)Rib-ol`) (a266319)
- `wurcs_to_iupac` refuses sugars joined by a linker instead of dropping the linker (a266319)
- `wurcs_to_iupac` reads sialic acids of unstated stereochemistry as `Neu5Ac` or `Neu5Gc` (a266319)
- `wurcs_to_iupac` refuses cyclodextrins instead of writing them as linear chains (bb74240)
- `wurcs_to_iupac` names acetylated D-fucoses and D-FucNAc of unknown ring size `D-Fuc4Ac`, `D-FucNAc4Ac`, and `D-FucNAc` (were `6dGal4Ac`, `6dGalNAc4Ac`, and `6dGalNAc`) (ce4ae0f)
- `glytoucan_to_glycan` names D-fucose `D-Fuc` instead of `6dGal` (`G65356JB`) (1ada38b)
- `glytoucan_to_glycan` resolves about 20,000 more GlyTouCan IDs (a266319)
- `PDB_TO_IUPAC` maps the GLYCAM codes `0NB`, `0QB`, `0eB` and `0kB` to their beta anomers (`0NB` is `D-All(b`) (9044d81)
- `canonicalize_iupac` no longer reads single residues such as `GlcN3Lac` (raised an `IndexError`) and `GlcOS6S` (became a sialylated N-glycan) as Oxford names (8c0a477)
- `get_class` and `enforce_class` call a chitobiose core N when its distal GlcNAc carries a branch (`Man(b1-4)[Fuc(a1-3)]GlcNAc(b1-4)[Gal(b1-4)Fuc(a1-6)]GlcNAc`) (51c7758)
- `canonicalize_iupac` keeps a methylphosphate on its position (`Man6PMe`, was `ManMe6P`) (51c7758)
- `get_class` no longer calls a glycan that ends in an anhydro sugar (`IdoA2S(a1-4)2,5-Anhydro-Man`) an O-glycan (0d1298d)
- `canonicalize_iupac` reads position lists of methyl groups (`Rha2,3,4Me3` is `Rha2Me3Me4Me`) (ef9dee9)
- `canonicalize_iupac` reads dash-separated chains of sulfated and acidic residues (`IdoA2S-GlcNS6S` is `IdoA2S(?1-?)GlcNS6S`, was `IdoAGlcNS2S6S`) (9890212)
- `canonicalize_iupac` no longer reads chains such as `GlcA2S-GlcNS6S` as Oxford names (9890212)
- `canonicalize_iupac` reads sulfates and phosphates in parentheses behind their residue (`Gal(6S)b1-4GlcNAc` is `Gal6S(b1-4)GlcNAc`) (9890212)
- `canonicalize_iupac` trims a spacer behind a sulfated or acidic residue (`Gal(b1-3)GalNAc6S-Sp8`) (9890212)
- `canonicalize_iupac` drops the dashes around a parenthesized linkage (`GlcA-(1→3)-GalNAc` is `GlcA(?1-3)GalNAc`) (9890212)
- `canonicalize_iupac` reads `GlcUA`, `IdoUA`, and `HexUA` as `GlcA`, `IdoA`, and `HexA` (9890212)
- `canonicalize_iupac` keeps a numbered glyceric acid or N-lactoyl on its position (`Rha2GroA`, was `RhaA2Gro`) ()
- `canonicalize_iupac` keeps a reducing end that ends in `Hb` or `Ala` whole (`Qui4NHb`, was `QuiH4N`) ()
- `glycan_to_csdb` and `csdb_to_iupac` write and read glyceric acid and serinol as CSDB does (`Glc6PGroA` is `l?GroA(2-P-6)?DGlcp`) ()
- `canonicalize_iupac` reads amides and glyceric acid phosphates in CSDB repeating units (`[x?GroN(2-6)]bDGlcpA` is `GlcA6GroN`) ()
- `canonicalize_iupac` reads CSDB repeating units as it reads oligomers (`[lS3HOBut(1-4)]aDQuip4N` is `Qui4NHb`, was `Qui4N4lS3HOBut`) ()
- `canonicalize_iupac` raises on CSDB alternatives of different residues or groups (`<<x?Thr(2-6)|x?Ser(2-6)>>`) instead of garbling them ()
- `csdb_to_iupac` and `glycan_to_csdb` know xylulose (`bDXulf`), 8-epi-acinetaminic acid (`aX8eAcip`), and malonyl groups (`xXMal`) ()
- `canonicalize_iupac` reads CSDB amino acids of unknown ring size (`xLAla?(2-6)` on `GalA` is `GalA6Ala`) ()
- `canonicalize_iupac` reads a CSDB acetyl written into the chain (`bDGlcpA(1-3)Ac(1-2)?DGalpN` is `GlcA(b1-3)GalNAc`) ()

##### Deprecated ⚠️

#### tokenization
##### Added ✨
- `get_ion_mzs` and `mz_to_composition` take the adducts `Ca2+` and `Mg2+` (`[M+Ca]2+`) (51c7758)
- `PEPTIDE_MODIFICATIONS` knows `Carboxymethyl` (050a9d8)
- `PEPTIDE_MODIFICATIONS` knows `Dicarbamidomethyl`, `Met->Hsl`, and `Met->Hse` (a5f81f1)
- `composition_to_mass`, `glycan_to_mass`, and `get_formula` take `sample_prep = 'deuteroperacetylated'` (CD3CO acetyls) (0d1298d)
- `composition_to_mass`, `glycan_to_mass`, and `get_formula` take `sialic_derivatization = '3-NPH'` (3-nitrophenylhydrazides of sialic acids) (ef9dee9)

##### Fixed 🐛
- `map_to_basic`, and with it `glycan_to_composition` and `structure_to_basic`, maps furanoses (`Araf`, `Fruf6P`), ketoses (`Fru`) and apiose to their mass class, so their glycans no longer get an empty composition (9af7ba4)
- `map_to_basic`, `glycan_to_composition` and `composition_to_mass` know the 6-deoxy-HexNAc class `dHexNAc` (`QuiNAc`, `FucNAc`, `RhaNAc`, `6dTalNAc`, `6dAltNAc`, `FucfNAc`), so their glycans no longer get an empty composition; `get_possible_monosaccharides` and `de_wildcard_glycoletter` take it as a wildcard (dcc94e8)
- Peracetylated masses and formulas acetylate the nitrogen of an N-sulfated hexosamine (`GlcNS`) (0d1298d)
- `get_formula({}, sample_prep = 'deuteropermethylated')` gives the reducing end's formula (raised an `AttributeError`) (0d1298d)
- `glycan_to_composition` and `glycan_to_mass` count every substituent of a position list (`Gal3,4S2` has two sulfates) (ef9dee9)
- `glycan_to_composition` counts sialic acids outside `lib` (`Neu5Gc7Ac8Ac9Ac` raised a `ValueError`) (ef9dee9)

#### annotate
##### Added ✨
- `annotate_dataset(n_jobs = 4)` counts known and custom motifs in several processes, for datasets of thousands of glycans; `n_jobs = -1` uses every CPU core (f7307f6)

##### Changed 🔄
- `annotate_dataset(feature_set = ['graph'])` computes the graph features once per glycan topology and is over twice as fast on 2,000 glycans, with identical results (727fe92)
- `annotate_dataset` counts motifs in all glycans at once and is 2-5 times as fast (3b2a91f)

##### Fixed 🐛
- `annotate_dataset` counts furanoses and ketoses (`Araf`, `Fru`) in the class columns (`Pen`, `Hex`) of datasets mixing structures and compositions (c4e0d93)
- `annotate_glycan_topology_uncertainty` holds chain motifs to their terminal/internal positions in glycan graphs, as in strings (3b2a91f)

#### analysis
##### Added ✨
- `get_differential_expression` and `get_glycanova` take R-style `formula`, `contrast`/`test`, and `metadata` (`formula = '~ genotype * treatment'`) (f806ac8)
- `get_time_series` and `get_lectin_array` take `formula`, `test`, and `metadata` (`formula = '~ day * group'` tests trends that differ between groups) (ca0bfa6)
- `get_glycoshift_per_site` takes `formula`, `contrast`, and `metadata` (`formula = '~ subject + group'` compares glycan shifts within subjects) (ca0bfa6)
- `get_biodiversity` takes `formula`, `test`, and `metadata` (`formula = '~ treatment + batch'`), for alpha and beta diversity (bb74240)
- `get_cosinor` takes `formula`, `test`, and `metadata` (`formula = '~ rhythm * diet'` tests rhythms that differ between groups) (53cfe2f)
- Formulas take a random intercept for repeated samples (`formula = '~ group * day + (1 | subject)'`) (5b12a07)
- `get_SparCC` takes `formula` and `metadata` (`formula = '~ group'` correlates within groups) (e64f779)
- Formulas of `get_time_series` read `subject` and `sample` from sample names (`T1_h5_r1`) (e64f779)
- `get_pvals_motifs(learn = 3)` also tests motifs it learns from the data (e.g., `rSia(a2-6)-([!GlcNAc(b1-3)])-Gal`) (f49c521)

##### Changed 🔄
- `get_differential_expression` and `get_glycanova` are faster on glycoproteomics data (5be93a1)
- `get_pvals_motifs` needs a tenth of the memory on wide tables, with identical results (8240d89)
- With covariates, effect sizes, equivalence tests, and post-hoc tests use the fitted model (residual SD; partial omega² in `get_glycanova`) (f806ac8)
- `get_glycanova(interaction = ...)` tests part contexts with an empty cell on their remaining df, as R does (f806ac8)
- `get_differential_expression(interaction = ..., paired = True)` tests Levene across the four cells (f806ac8)
- `get_lectin_array` tests every motif (`p-val`, `corr p-val`, `significant`) instead of sorting scores into tiers (`significance`) (53cfe2f)
- `get_time_series` moderates variances (53cfe2f)
- `get_time_series`, `get_jtk`, and `get_cosinor` test glycoforms within their glycosite (53cfe2f)
- `paired = True` fits a random intercept per pair in `get_differential_expression`, `get_glycoshift_per_site`, and `get_biodiversity` (5b12a07)
- `get_glycoshift_per_site` moderates variances (5b12a07)
- `get_biodiversity` moderates variances across glycosites (5b12a07)
- `get_time_series` counts technical replicates as one sample and compares each sampleID with itself (e64f779)
- `plot_embeddings` embeds the glycans with the pretrained SweetNet instead of reading a stored table (5283502)

##### Fixed 🐛
- `get_pvals_motifs(zscores = False)` z-scores only the label column, so a text column no longer raises a `TypeError` (c6b336c)
- `get_differential_expression(paired = True)` sets the equivalence margin from the SD of the paired differences (f806ac8)
- `get_time_series` reads timepoints with the unit after the number (`DMSO_8h_1`) (ca0bfa6)
- Which glycan comes first no longer decides between ALR and CLR; most glycans have to be N-glycans for ALR (ca0bfa6)
- `get_pvals_motifs` names the problem when a table holds no measured value (was a ZeroDivisionError) (8240d89)
- `get_biodiversity(paired = True)` keeps the pairs in its PERMANOVA and ANOSIM (bb74240)
- `get_biodiversity(circadian = True)` takes a single number as `periods` (bb74240)
- `get_biodiversity` names the problem when a table holds no measured value (bb74240)
- `get_glycanova` refuses repeated sample names instead of mixing up their values (bb74240)
- `get_cosinor` fits every sample instead of the timepoint means and accounts for batch effects of whole timepoints (53cfe2f)
- `get_jtk` and `get_biodiversity(circadian = True)` correct their p-values for the phases and periods tried (53cfe2f)
- `get_pvals_motifs` compares motif counts per glycan instead of counts weighted by the value of each glycan-sample pair, which called common motifs enriched (f49c521)

#### graph
##### Added ✨
- `subgraph_isomorphism(return_matches = True)` returns the matches of glyco-regexes (`rHex-HexNAc`) (3b2a91f)

##### Fixed 🐛
- `glycan_to_nxGraph(libr = ...)` indexes a glycoletter outside `libr` as unknown instead of raising (`Kdo(?2-5)`) (5283502)
- Comparisons and motif searches read a modification with open positions on an alditol (`Glc3/6P-ol`) (753ed4f)
- `compare_glycans` finishes on identical glycans with many anchored floating parts (753ed4f)

#### draw
##### Fixed 🐛
- `GlycoDraw(highlight_motif = 'r...')` highlights every match of a glyco-regex, and only where its lookarounds hold (3b2a91f)

#### regex
##### Added ✨
- Glyco-regexes nest groups and branches (`[Galb4-([Fuca3])-GlcNAcb3]{2,}`) (3b2a91f)
- Glyco-regexes take motif names (`<Internal_LewisX>-Gal`) (3b2a91f)
- Glyco-regexes can be written in IUPAC-condensed (`Gal(b1-4)[Fuc(a1-3)]GlcNAc`) (3b2a91f)
- Glyco-regexes take a linkage behind alternatives (`[Gal|Man]b4-GlcNAc`) (3b2a91f)
- `get_match(return_matches = 'nodes')` returns the nodes of each match (3b2a91f)
- `explain_match` counts the matches up to each chunk (`matches_so_far`) and explains a pattern without a glycan (3b2a91f)

##### Changed 🔄
- `get_match` is faster (3b2a91f)
- `*`, `+`, and `{n,}` have no upper limit and can follow a bare residue (`Neu5Ac+`) (3b2a91f)
- Lazy quantifiers take as few residues as the rest of the pattern allows (`Neu5Ac-[.]*?-Man`) (3b2a91f)
- `[^Gal]` at the start of a pattern matches a residue, as it does elsewhere; `!Gal` still asserts absence there (3b2a91f)

##### Fixed 🐛
- `[^Gal|Man]` excludes every listed residue (3b2a91f)
- Alternatives can be classes without a quantifier (`[Hex|Fuc]-HexNAc`) (3b2a91f)
- Branches at the start or end of a pattern count (`([GlcNAc]){2}-Man`) (3b2a91f)
- Lookarounds inside a pattern apply to the residue they are written at (`Gal-(?<!Fuc-)GlcNAc`) (3b2a91f)
- A match with an optional branch is no longer reported as two fragments (3b2a91f)
- `([!Fuc])` asserts absence of that branch even without a linkage (f49c521)
- `([^Fuca3])` takes a branch that is not it, instead of asserting absence (f49c521)
- The linkage shorthand covers all ketoses (`Kdoa4-Kdo`) (3b2a91f)
- `motif_to_regex` converts motifs with nested branches (3b2a91f)

##### Deprecated ⚠️
- Removed `specify_linkages`, `replace_patterns`, `convert_pattern_component`, `filter_matches_by_location`, `parse_pattern`, and `reformat_glycan_string` (3b2a91f)

### glycan_data
#### loader
##### Added ✨
- `GlycoDataFrame.metadata` holds a dataset's per-sample variables, such as `subject` or `day` (1bf6a0e)
- `df_glycan` and its sub-datasets (`df_species` etc) have been curated and expanded to their v13 versions (51c7758)

##### Changed 🔄
- `df_glycan` and `df_species` are now v13, with duplicate glycans merged and annotations corrected (a266319)
- `df_glycan`, `df_species`, and `glycan_binding` spell xylulose `Xul` (`Xulf(b2-3)D-Fuc(a1-3)Xulf`) ()

##### Fixed 🐛
- `glycan_binding` names D-fucose `D-Fuc` instead of `6dGal` in two glycans (1ada38b)
- `glycan_binding` merges three columns that split one glycan's measurements under a garbled name (`Gal(b1-3)[Fuc(a1-4)]GlcNAc.1`) (c6b336c)
- `glycan_binding` merges the two columns of `Fuc(a1-3)Xulf(b1-3)Fuc`, one of which spelled it `Xluf` ()
- `GlycoDataFrame.glyco_filter` takes glyco-regexes without a parenthesis (`rHex-HexNAc`) (3b2a91f)

#### stats
##### Added ✨
- `censored_contrast_test` and `manova_design` test any contrast of a linear model, for absent features and compositional shifts (f806ac8)
- `permanova_design` tests any hypothesis of a linear model by PERMANOVA; `anosim` takes `pairs` (bb74240)
- `manova_design` and `permanova_design` test designs with a random intercept (5b12a07)

##### Changed 🔄
- The test of the logistic regression behind `multi_feature_scoring` no longer uses scikit-learn's `liblinear` solver, which scikit-learn 1.12 removes (28dd58f)

##### Deprecated ⚠️
- Removed `get_glm` and `process_glm_results` (5b12a07)

##### Fixed 🐛
- `moderated_variance` leaves zero variances, such as a glycosite's reference glycoform, out of the prior (1bf6a0e)
- `impute_biosynthetic` no longer depends on the order of samples or glycans (ca0bfa6)
- `cosinor_fit` fits every sample instead of the timepoint means (53cfe2f)
- `partial_corr` no longer gives a perfect correlation of a few samples p = 0 (e64f779)

### network
#### biosynthesis
##### Added ✨
- `get_differential_biosynthesis` takes `formula`, `contrast`, and `metadata` (`formula = '~ group + C(day)'`) (ca0bfa6)
- `get_biosynthetic_coherence` takes `formula`, `contrast`, and `metadata` (`formula = '~ group + batch'`) (bb74240)
- `get_differential_biosynthesis` takes tables with the glycans in the index (bb74240)
- `apply_constraints` and `monolink_to_glycoenzyme` take glyco-regex contexts (`rGlcNAc(b1-2)-Man(a1-3)-([!GlcNAc(b1-4)])-Man(b1-4)`) (f49c521)

##### Changed 🔄
- `paired = True` fits a random intercept per pair in `get_differential_biosynthesis` and `get_biosynthetic_coherence` (5b12a07)

#### degradation
##### Added ✨
- New module: `digest_glycan` digests a glycan with exoglycosidases in silico, from a shipped table of 19 enzymes (`get_exoglycosidases`) (f49c521)

### ml
#### models
##### Changed 🔄
- `prep_model('SweetNet', trained = True)` takes the class count from the weights, so `num_classes` is optional (5283502)
