# Changelog

## [1.13.0]

### motif
#### processing
##### Added ✨

##### Changed 🔄

##### Fixed 🐛
- `PDB_TO_IUPAC` maps furanose residue codes to furanoses and D-arabinose codes to `D-Ara` (`0AD` is `D-Araf(a`) ()

##### Deprecated ⚠️

#### tokenization
##### Fixed 🐛
- `map_to_basic`, and with it `glycan_to_composition` and `structure_to_basic`, maps furanoses (`Araf`, `Fruf6P`), ketoses (`Fru`) and apiose to their mass class, so their glycans no longer get an empty composition (9af7ba4)

#### annotate
##### Fixed 🐛
- `annotate_dataset` counts furanoses and ketoses (`Araf`, `Fru`) in the class columns (`Pen`, `Hex`) of datasets mixing structures and compositions ()
