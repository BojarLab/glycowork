# Changelog

## [1.12.1]
- Raised required `viscose` version to `0.4.1` (1b93b15, 0424688)
- Raised required `glycorender` version to `0.6.1`, with which PDFs from `GlycoDraw` are tagged PDFs that carry the drawing's description as alt text for screen readers (0424688)
- Every glycowork module now loads only what it uses: `import glycowork` takes 2 ms instead of 0.9 s, scripts that parse, canonicalize, or weigh glycans start 4-5x faster (`canonicalize_iupac`, `glycan_to_mass`) and 14x faster for `IUPAC_to_SMILES`, as they load neither numpy, pandas, nor the drawing code, and building a network with `construct_network` no longer loads scipy, which saves 0.9 s (390f8d1)

### motif
#### processing
##### Added ✨
- Added `glycan_to_csdb`, which writes CSDB Linear as the Carbohydrate Structure Database does, and `csdb_to_iupac`, which reads it (1b93b15)

##### Changed 🔄
- `canonicalize_iupac` reads CSDB Linear residue by residue, so diamino sugars (`RhaNAc3NAc`, `ManNAcA3NAc`), uronamides, phosphoethanolamines, lactyl and 3-hydroxybutyryl groups get lib's names (1b93b15)

##### Fixed 🐛
- Fixed `get_class` returning an empty class for milk oligosaccharides with a `Fuc(a1-3)` on the reducing-end `Glc` (5f37044)
- Fixed `get_class` calling N-glycans with a single reducing-end `GlcNAc` (endoglycosidase products and cytosolic free N-glycans, ending in `Man(b1-4)GlcNAc`) O-glycans, and `enforce_class` admitting them to the O, free, and lipid classes (dc48dbb)

##### Deprecated ⚠️

#### tokenization
##### Added ✨
- Added the metabolic chemical reporter residues `HexNAz`, `HexNGly`, `Neu5Az`, and `Neu5Gly` (`REPORTER_RESIDUES`) as composition keys with masses and formulas in every sample preparation, and the azidoacetyl and aminoacetyl substituents, so that compositions and sequences of cells fed Ac4GalNAz, Ac4GlcNAz, or Ac4ManNAz weigh, convert, and draw, as azides or as the amines DTT or TCEP reduce them to; `glycan_to_composition` counts `GalNAz`, `Neu5Az9Ac`, or `GlcNGly` of a sequence under these keys, so its composition matches the instrument's (3d8fd27, )
- Added the peptide modifications `Pyro-carbamidomethyl`, `AEBS`, `Diethyl`, and the isotope-coded labels of stable-isotope dimethyl labeling (`Dimethyl:2H(4)`, `Dimethyl:2H(4)13C(2)`, `Dimethyl:2H(6)13C(2)`) and of diethyl labeling (`Diethyl:13C(4)`), so glycopeptides carrying them weigh (dc48dbb, ac3db2d, 811dd27, 0424688)

##### Fixed 🐛
- `glycan_to_composition(sialic_linkage = True)` leaves a sialic acid that is already a lactone (`Neu1,7lactone5Ac`) as `Neu5Ac` beside its `-H2O`, which gave it a second lactone as `Neu5Ac_a2-3` (cb652bd)

#### draw
##### Added ✨
- Added `draw_glycans_in_sheet`, which draws glycans as SNFG pictures into any openpyxl worksheet, one per row at one scale (compositions too), so a workbook of several sheets can hold them, and `add_svg_twins`, which gives the pictures of a saved workbook their vector twins on every sheet; `plot_glycans_excel` is built on them, its output unchanged (811dd27)

##### Fixed 🐛
- `GlycoDraw` starts a reducing-end label just past the end of its bond, whatever its width; the label ran into the bond, and in compact mode across the root symbol (e78b66e)
- SVGs saved from `GlycoDraw` keep `glycorender`'s letter spacing of 0.05 em, so their labels are as wide as in the PNG and PDF (e78b66e)
- `annotate_figure` widens any SVG to hold the glycans it places to the right of everything, which landed off the page of SVGs not made by `viscose` (e78b66e)
- Fixed layout-ing of extended bisecting GlcNAc structures in `GlycoDraw` (811dd27)

#### analysis
##### Added ✨
- `get_time_series` now takes `covariates` (e.g., disease status, sex, batch, or sequencing depth), so a linear trend against time or any continuous variable, such as age or dose, is the one given them, with its OLS p-value on the residual degrees of freedom of the full model (f849705)
- `get_volcano` describes its plot for screen readers, as alt text that every file of it carries: how many features rise and fall past the thresholds, the largest changes each way, and the highlighted ones (0424688)

##### Fixed 🐛
- `get_pca` plots every sample when the metadata has a `sample` column, which left the plot empty (e78b66e)
- `get_time_series` now reads bare-number timepoints whole (`K1_63_1` as 63), which it read without their first digit (f849705)
- `get_differential_expression` with `covariates` now leaves a motif's redistribution untested when too few samples measured all of its parts, which stopped the whole run (f849705)

#### annotate
##### Fixed 🐛
- Made sure composition-only glycans get the same `dHex` -> `Fuc` and `Sia` = `Neu5Ac` + `Neu5Gc` operations as structure-glycans in `get_k_saccharides` (a6fa0f9)

#### graph
##### Changed 🔄
- `subgraph_isomorphism` matches motifs with floating parts (several unconnected parts) in glycans without networkx's VF2 when `return_matches` is off, as it did for one-part motifs: same answers, 4-13x faster on such motifs (2ef5353)

### glycan_data
#### data_entry
##### Added ✨
- `read_glycoproteomics` now reads Glyco-Decipher's per-run `GlycoPeptideQuantificationArea.txt`, as deposited with its raw files, one sample per file (0008ba3)
- `read_glycoproteomics` now reads the psm.tsv of older FragPipe glyco searches, which carry the glycan in `Observed Modifications` (4aa8819)

##### Fixed 🐛
- `read_glycoproteomics(level = 'psm')` keeps GlycanFinder's fraction in the run (`<file>:F1`), so the same scan number in two fractions stays two spectra (e78b66e)

#### stats
##### Fixed 🐛
- Covariates that repeat one another now say so in the error of `get_differential_expression`, `get_glycanova`, and `get_time_series`, which blamed the groups (cb652bd)

#### loader
##### Added ✨
- Added new curated N-glycoproteomics datasets: `mouse_thymus_aging_N_PMID40704636`, `human_serum_gastriccancer_N_PMID38084450`, `human_hek293_2ff_N_PMID39930009`, `mouse_brain_microbiome_N_PMID39930009`, and `human_serum_liverdisease_N_PMID38561745` (0008ba3, 4aa8819)