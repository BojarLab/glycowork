# Changelog

## [1.12.3]
- The desktop app marks each sample group in the sample list and the Assign menu with the color its points have in the PCA and PCoA ()

### motif
#### processing
##### Added ✨

##### Changed 🔄

##### Fixed 🐛
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, numbers L-arabinitol (`Ara-ol`, WURCS `h221h`) from C1 again, so its linkage and substituent positions are no longer mirrored: `glycan_to_wurcs` writes it from C5, as WURCS does, and `Man(b1-5)Ara-ol` came back as `Man(b1-1)Ara-ol`; `glytoucan_to_glycan` returns G49912TC as `Rha(a1-2)Ara-ol` (df_glycan's G15645HT), where it gave `Rha(a1-4)Ara-ol` (1172c85)

##### Deprecated ⚠️
