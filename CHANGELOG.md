# Changelog

## [1.12.3]
- The desktop app marks each sample group in the sample list and the Assign menu with the color its points have in the PCA and PCoA (e772034)
- The desktop app analyzes tables whose samples have numbers (`1`) or composition-like names (`S1`), and takes groups from a text column of tables with samples as rows (736696d)
- The desktop app shows the coverage plot and heatmap of large datasets, such as 7,108 glycoforms (736696d)
- The desktop app shows masses in full in the Sequences tab (`2530.8938`, not `2.53e+03`) (736696d)
- The desktop app opens files dropped on its text boxes (736696d)
- The desktop app says when it cannot write a CSV, and asks before quitting while a table is being written (736696d)
- The desktop app no longer installs an update whose download broke off (736696d)
- Bumped `viscose` requirement to `0.4.4` (151c952)
- The `ml` extra requires `torch<2.16`, as torch 2.16 removed `torch.jit.script`, without which `torch_geometric` fails to import (b98bbf5)

### motif
#### tokenization
##### Added ✨
- `PEPTIDE_MODIFICATIONS` names `Methylthio` (+CH2S, Unimod 39), the Cys modification of methyl methanethiosulfonate (MMTS) alkylation, as in `NC[Methylthio]SK` (151c952)
- `modification_formula_dict` gains `RFMS` (RapiFluor-MS) and `InstantPC` (141887d)

##### Fixed 🐛
- `map_to_basic` maps allose, altrose, gulose, idose and talose and their derivatives to their mass class (141887d)
- `map_to_basic` maps D-/L-prefixed residues (`D-Rha`) to their class (141887d)
- `glycan_to_composition` reads residues outside `lib` whose substituents it counts (`GalNAc3S4S6S`) and anhydro residues (141887d)
- `glycan_to_mass` and `get_formula` no longer cap the hydroxyls an anhydro bridge or unsaturated uronic acid removed when permethylated or peracetylated (`Gal(b1-4)3,6-Anhydro-Gal`) (bde4b05)
- Permethylated free amines (`Gal(b1-4)GlcN`) weigh as trimethylammonium in `composition_to_mass`, `glycan_to_mass` and `get_formula` (736696d)
- `glycan_to_mass` and `get_formula` no longer derivatize serinol amides written without a position (`GlcAGroN`) under `sialic_derivatization` (736696d)

#### processing
##### Added ✨
- `glycan_to_linearcode` writes glycans in LinearCode, the notation of the CFG glycan arrays and GlycomeAtlas (`Ab4(Fa3)GNb2Ma3(Ma6)Mb4GNb4GN;`), with branches in LinearCode's own order (1a7c4b8)

##### Changed 🔄
- `sanitize_iupac`, and with it `canonicalize_iupac`, sets linkage positions that their residue does not have to `?`, such as `Gal(b1-9)Glc` to `Gal(b1-?)Glc`, which were passed on as-is (as WURCS `a9-b1`, or `a0` for `Gal(b1-6)Ara-ol`); its new `verbose` keyword (default False) prints each position it sets to `?`. `glycan_to_wurcs` and `glycan_to_glycoct` now run their input through `sanitize_iupac` as well (4e3f0cd)

##### Fixed 🐛
- `glycan_to_smiles`, `glycan_to_mass`, `smiles_to_iupac`, `glycan_to_wurcs`, and `wurcs_to_iupac` read `EtN` as ethanolamine (2-aminoethyl, as in df_glycan's `Man1EtN` and `GlcNAc1EtN`), where they read an ethyl group plus an amine on the next free carbon, so that `Glc1EtN` came out as `GlcN1Et`, 16 Da too light (dd51821)
- `glycan_to_smiles`, `glycan_to_mass`, `get_formula`, `smiles_to_iupac`, `glycan_to_wurcs`, `wurcs_to_iupac` and `canonicalize_iupac` read `EtN` and `GroN` on a uronic acid's carboxyl (`GlcA6EtN`, `GalAGroN`) as its ethanolamine and serinol amides (736696d)
- `smiles_to_iupac` names an alditol that has two names by IUPAC's alphabetical rule (2-Carb-2.2.2: `D-Ara-ol`, not `Lyx-ol`; `L-Glc-ol`, not `Gul-ol`; `D-Alt-ol`, not `Tal-ol`), keeps the numbering of an amino alditol's amino sugar (`TalNAc-ol`), and numbers an alditol from the end whose phosphate links it to the rest of the glycan, so that `D-Ara1P-ol(1-3)Rha` and the df_glycan glycans with it no longer fail with 'found 2 reducing ends', and `Man(b1-5)D-Ara-ol` no longer comes back as `Man(b1-1)Lyx-ol` (1879e85)
- `linearcode_to_iupac`, and with it `canonicalize_iupac`, reads LinearCode residues better now (1a7c4b8)
- `PDB_TO_IUPAC` maps `MFU` (methyl alpha-L-fucopyranoside) to `Fuc1Me(a`, with its anomer like every other code (1a7c4b8)
- `PDB_TO_IUPAC` reads six more residue names that GlycoShape writes in its structures, in GLYCAM's notation where the PDB has no code: `5AD` (alpha-D-Araf linked at O5), `ZOA` (alpha-D-GalA linked at O2 and O3, and `ZOA2SO3` for its 2-sulfate), `4OB` (beta-D-GalA linked at O4), `2kB` (beta-L-Gul linked at O2), and `BTR` (QuiNAc4NAc) (151c952)
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, reads uronic acids that `wurcs_tokens.json` lacks from their skeleton, so that 2-deoxy-D-arabino-hexuronic acid (WURCS `ad122A`, written by `glycan_to_wurcs` for `D-2dAraHexA`) comes back as `D-2dAraHexA`, where it was read as `HexA` of unknown stereochemistry (c1e8a75)
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, keeps the anhydro bridge of 1,5-anhydro-N-acetylglucosaminitol (WURCS `h2122h_1-5_2*NCC/3=O`), which it read as `GlcNAc-ol`, so that `GlcNAc(b1-4)1,5-Anhydro-GlcNAc-ol` and the other df_glycan glycans ending in it came back from WURCS as a different molecule (5d0314c)
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, numbers L-arabinitol (`Ara-ol`, WURCS `h221h`) from C1 again, so its linkage and substituent positions are no longer mirrored: `glycan_to_wurcs` writes it from C5, as WURCS does, and `Man(b1-5)Ara-ol` came back as `Man(b1-1)Ara-ol`; `glytoucan_to_glycan` returns G49912TC as `Rha(a1-2)Ara-ol` (df_glycan's G15645HT), where it gave `Rha(a1-4)Ara-ol` (1172c85)
- `glycan_to_wurcs` writes ethyl groups (`Gal3Et`, `Neu5Ac1Et`) as `*OCC`, not `*OC/2C`, which GlyCosmos reads as two methyls (736696d)
- `get_class` and `enforce_class` recognize N-glycans with any branch on the reducing-end GlcNAc (`GlcNAc(b1-4)[Fuc(a1-3/6)]GlcNAc`) (2634df3)
- Class wildcards (`Hex`, `HexN`, `HexOP`, `HexNAc-ol`) also match D-/L-prefixed, modified and alditol members (`L-Gal`, `Man6P`, `GlcNAc-ol`) (141887d)
- `canonicalize_iupac` drops a stray slash before or after a linkage's positions (`Gal(?1-3/4/)`), which turned a floating residue into one named `Gal?1-3/4/` (bde4b05)

##### Deprecated ⚠️

#### analysis
##### Added ✨
- `get_differential_expression` takes `interaction = (group3, group4)` and tests whether the change from group1 to group2 differs from the change from group3 to group4 (a drug's effect without and with a second drug, a knockout's in two backgrounds): the difference in differences on the log-ratio scale, by a moderated t-test of one contrast of the four group means (with covariates and TREAT too), or with `paired = True` of the paired changes; motif decompositions test the interaction as well (3b7f608)
- `get_glycanova` takes `interaction`, a second factor label per sample, and tests the groups-by-factor interaction by a moderated F test of the additive model against one mean per cell, with partial omega squared and post-hoc differences in differences of every two groups between every two levels (3b7f608)
- A feature absent from a whole group (cell) is tested for the interaction on the log-ratio scale, with its non-detections censored below the lowest value detected in their sample, since tests of detection alone never call a glycan lost only in a double knockout; a call also needs its detection to differ beyond chance within the groups and within the levels (exact stratified Fisher tests), so that glycans present in some samples only, which empty a cell by chance, are not called, and a glycan lost in one cell of three samples is not called, like one lost in a group of three (3b7f608)

##### Fixed 🐛
- `get_differential_expression`, `get_glycanova`, `get_biodiversity`, `get_roc`, `get_time_series`, `get_jtk`, `get_cosinor`, `get_SparCC` and the other analyses that go through `preprocess_data` cap outliers on each sample's relative abundances, where they capped the raw abundances before normalizing them to percent: a sample with more material loaded had every glycan capped as an outlier, so its results depended on how much of it was measured (scaling one sample of `human_ovarian_O_PMC4468167` 7x moved the Log2FC of glycans detected in both groups by up to 0.32 and their p-values by up to 0.58, and now by 0.014 and 0.007); datasets that are already percentages are unchanged, except for glycans listed twice (294b2ee)
- `get_glycanova` with `motifs = True` and `covariates` no longer fails with 'The covariates are confounded with the groups' when the few samples that measured every part of a parent motif cannot tell a covariate from the groups (any continuous covariate on `human_colorectal_O_PMC9254241`); that motif's redistribution is left untested, as in `get_differential_expression` (3b7f608)

### glycan_data
#### loader
##### Fixed 🐛
- `df_glycan` gives `K562_cell_line` its Cellosaurus ID, CVCL_0004, where it had DUTKO-1's (CVCL_6217) (bde4b05)
- `fish_intestine_infection_O_10_2139ssrn_7005880` cites its published paper (PMID 42810465) instead of the preprint (bde4b05)

#### stats
##### Added ✨
- `censored_interaction_test`, the interaction test of features absent from a whole cell; `manova_wilks`, `context_terms` and `_covariate_fit` take `factor`, for the interaction of the groups with a second factor (3b7f608)
- `replace_outliers_winsorization` takes `relative`, which ranks each value as a share of its sample's total (or of the total of the rows in a boolean mask), for abundances that are normalized afterwards (294b2ee)
- `_covariate_fit` takes `contrast`, hypotheses about the cell means (one row each, over the groups and, with `factor`, its levels within each group), and then returns their sum of squares and, for a single one, its variance factor (a1ce5b9)

##### Fixed 🐛
- `omega_squared` gives 0 for a feature without any variance, such as a glycosite's ALR reference glycoform, where it divided 0 by 0 (294b2ee)
- `impute_biosynthetic` gives the same imputations for inputs that differ only by rounding: its censored glycan levels keep the detection limit at least 0.1 log2 soft (2634df3)
- `impute_biosynthetic` fits each sample as percent of its measured total and imputes it in its own units, and measured values come back exactly as they went in: its fit was not exactly equivariant to a sample's scale, so a sample with more material loaded moved every imputation (2634df3)
- `impute_and_normalize` sets the floor of a glycan without any detection in a group as a share of each sample (1e-7 %, 1e-5 % beyond two groups), where it added it in raw units, so the floor's share, and through it the other glycans' p-values, depended on how much of a sample was measured (2634df3)
- `impute_biosynthetic` fits its factor model to convergence, where it stopped after 30 rounds of alternating least squares, up to 2.3 log2 short of the optimum: shifts between the glycan intercepts and the sample activities change no fitted value, and each round now solves for the best one, so the fit converges in tens to hundreds of rounds instead of thousands; held-out cells of 38 bundled datasets are imputed about 1% more accurately, and on the 26 contrast datasets with missing values 10 of 185 glycan calls of `get_differential_expression` change, 1 of 202 motif calls and 1 of 57 `get_glycanova` calls (2634df3)

### network
#### biosynthesis
##### Fixed 🐛
- `get_differential_biosynthesis` and `get_biosynthetic_coherence` no longer moderate the variance of a lone tested feature toward a prior made of itself, which only added an eighth to its degrees of freedom (a1ce5b9)
