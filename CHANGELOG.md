# Changelog

## [1.13.0]

### motif
#### processing
##### Added ✨

##### Changed 🔄

##### Fixed 🐛
- `PDB_TO_IUPAC` maps furanose residue codes to furanoses and D-arabinose codes to `D-Ara` (`0AD` is `D-Araf(a`) (c4e0d93)
- `PDB_TO_IUPAC` maps `WOA` to `GalA(a` (was `GalA(b`) and adds the 17 reducing-end GLYCAM codes of GlycoShape's current downloads (`ZaD`, `5AU`, `3BC`, `8SB`, and monosaccharide codes such as `0SB` and `0CD`), so glycontact annotates their structures (1bf6a0e)
- `max_specify_glycan` keeps `dHexNAc` instead of turning it into `FucNAc` in animals ()
- `glycan_to_smiles`, and with it `IUPAC_to_SMILES`, builds an alditol linked from its last carbon, such as the polyribitol phosphate of teichoic acids (`Rib5P-ol(5-1)Rib5P-ol`) and the Hib capsule (`Ribf(b1-1)Rib5P-ol(5-3)Ribf`), by numbering it from that end (`L-Rib1P-ol`), where it raised 'leaves from position 5 rather than its anomeric carbon' and `IUPAC_to_SMILES` returned an empty string for 126 df_glycan glycans ()

##### Deprecated ⚠️

#### tokenization
##### Fixed 🐛
- `map_to_basic`, and with it `glycan_to_composition` and `structure_to_basic`, maps furanoses (`Araf`, `Fruf6P`), ketoses (`Fru`) and apiose to their mass class, so their glycans no longer get an empty composition (9af7ba4)
- `map_to_basic`, `glycan_to_composition` and `composition_to_mass` know the 6-deoxy-HexNAc class `dHexNAc` (`QuiNAc`, `FucNAc`, `RhaNAc`, `6dTalNAc`, `6dAltNAc`, `FucfNAc`), so their glycans no longer get an empty composition; `get_possible_monosaccharides` and `de_wildcard_glycoletter` take it as a wildcard (dcc94e8)

#### annotate
##### Fixed 🐛
- `annotate_dataset` counts furanoses and ketoses (`Araf`, `Fru`) in the class columns (`Pen`, `Hex`) of datasets mixing structures and compositions (c4e0d93)

#### analysis
##### Added ✨
- `get_differential_expression` and `get_glycanova` take R-style `formula`, `contrast`/`test`, and `metadata` (`formula = '~ genotype * treatment'`) ()

##### Changed 🔄
- `get_differential_expression` and `get_glycanova` are faster on glycoproteomics data (5be93a1)
- With covariates, effect sizes, equivalence tests, and post-hoc tests use the fitted model (residual SD; partial omega² in `get_glycanova`) ()
- `get_glycanova(interaction = ...)` tests part contexts with an empty cell on their remaining df, as R does ()
- `get_differential_expression(interaction = ..., paired = True)` tests Levene across the four cells ()

##### Fixed 🐛
- `get_differential_expression(paired = True)` sets the equivalence margin from the SD of the paired differences ()

### glycan_data
#### loader
##### Added ✨
- `GlycoDataFrame.metadata` holds a dataset's per-sample variables, such as `subject` or `day` (1bf6a0e)

#### stats
##### Added ✨
- `censored_contrast_test` and `manova_design` test any contrast of a linear model, for absent features and compositional shifts ()

##### Fixed 🐛
- `moderated_variance` leaves zero variances, such as a glycosite's reference glycoform, out of the prior (1bf6a0e)
