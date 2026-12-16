# Changelog

## [1.12.3]
- The desktop app marks each sample group in the sample list and the Assign menu with the color its points have in the PCA and PCoA (e772034)

### motif
#### processing
##### Added ✨
- `glycan_to_linearcode` writes glycans in LinearCode, the notation of the CFG glycan arrays and GlycomeAtlas (`Ab4(Fa3)GNb2Ma3(Ma6)Mb4GNb4GN;`), with branches in LinearCode's own order ()

##### Changed 🔄
- `canonicalize_iupac`, `glycan_to_wurcs`, and `glycan_to_glycoct` warn when a linkage uses a position its residue does not have, such as `Gal(b1-9)Glc` or `Gal(b1-6)Ara-ol`, which were passed on as-is (as WURCS `a9-b1`, or `a0` for the alditol); the glycan is still returned, as the warning only asks to re-check the input ()

##### Fixed 🐛
- `linearcode_to_iupac`, and with it `canonicalize_iupac`, reads LinearCode residues better now ()
- `PDB_TO_IUPAC` maps `MFU` (methyl alpha-L-fucopyranoside) to `Fuc1Me(a`, with its anomer like every other code ()
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, numbers L-arabinitol (`Ara-ol`, WURCS `h221h`) from C1 again, so its linkage and substituent positions are no longer mirrored: `glycan_to_wurcs` writes it from C5, as WURCS does, and `Man(b1-5)Ara-ol` came back as `Man(b1-1)Ara-ol`; `glytoucan_to_glycan` returns G49912TC as `Rha(a1-2)Ara-ol` (df_glycan's G15645HT), where it gave `Rha(a1-4)Ara-ol` (1172c85)

##### Deprecated ⚠️
