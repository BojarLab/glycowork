# Changelog

## [1.12.2]
- Raised required `glycorender` version to `0.7.1`, which draws labels in Pyranova, a font with Century Gothic's metrics, wherever Century Gothic is not installed, so `GlycoDraw` drawings and `viscose` figures lay out alike on every machine, and sets a furanose's f in the true italic of the label's own font (d564b34)
- Raised required `viscose` version to `0.4.3` (d564b34)
- The documentation falls back to Pyranova wherever Century Gothic is not installed, and sets SNFG symbols inline through the Pyranova SNFG font: `<span class="snfg">Neu5Ac(a2-3)Gal(b1-4)GlcNAc</span>` shows the glycan as GlycoDraw draws it (d564b34)
- The desktop app shows every figure live through `viscose`: it fills its tab, zooms and pans, names the glycan or sample under the mouse, opens in viscose's figure editor, and saves as PDF, PNG, SVG (also with hover names), TIFF, EPS, or PowerPoint; the new Compose tab makes the session's figures the panels of one figure, laid out for a journal's column, a slide, or a poster, and saved in any of those formats; the volcano annotates every significant glycan, where it stopped at 15 (0d5efa3)

### motif
#### processing
##### Added ✨
- `glycan_to_glycoworkbench` writes glycans in the sequence format of GlycoWorkbench and GlycanBuilder (GWS), with GlycoWorkbench's own residue and substituent names and the child order of its canonical writer (73fd72e)

##### Changed 🔄

##### Fixed 🐛
- `canonicalize_iupac` raises a ValueError for unpaired parentheses (`Gal(b1-3`, a stray `)`), as it does for unpaired brackets, where it returned such a glycan unchanged ()
- `glycoworkbench_to_iupac`, and with it `canonicalize_iupac`, reads alternative positions (`--3/6a2D-NeuAc`), unknown anomeric carbons (`--4b?D-GalA`), GlycoWorkbench's residue names (KDO, KDN, dTal, Hept, Bac, BacNAc, 4uHexA, MeH), and its Me, Ac, NAc, Pyr, PC, PEtn, and PPEtn substituents into glycowork's names (`Neu5Ac9Ac`, `FucNAc`, `L-4dThrHexA4en2S`), where it crashed or kept them as residues of their own, and no longer leaves placeholder residues where a repeat closes (73fd72e)
- `canonicalize_iupac` raises a ValueError naming the cleavage marker for GlycoWorkbench fragments (`/#bcleavage`, `/#ycleavage`), instead of an IndexError or a residue called `/#ycleavage` (73fd72e)
- `wurcs_to_iupac`, and with it `canonicalize_iupac`, numbers L-arabinitol (`Ara-ol`, WURCS `h221h`) from C1 again, so its linkage and substituent positions are no longer mirrored: `glycan_to_wurcs` writes it from C5, as WURCS does, and `Man(b1-5)Ara-ol` came back as `Man(b1-1)Ara-ol` (1172c85)
- `canonicalize_composition` reads "Phosphate", "Sulfate", and "Sulphate" as P and S, which it kept as keys of their own (or rejected), so that such compositions in a glycan list matched no glycan (d564b34)

##### Deprecated ⚠️

#### tokenization
##### Added ✨
- `PEPTIDE_MODIFICATIONS` names Dioxidation (Unimod 425, +O2; on Trp, N-formylkynurenine), so `get_formula`, `composition_to_mass`, and the other glycopeptide functions read `W[Dioxidation]` (eca0af7)

##### Fixed 🐛
- `glycan_to_composition` now reads generic residues with counted substituents that `lib` lacks, such as `HexNAc6PCho`, `HexNAc6S`, and `Hex6P`, as their core plus the substituent, where it raised "Cannot map" (73fd72e)

#### draw
##### Fixed 🐛
- `plot_glycans_excel` writes its header row bold, framed, and centered under pandas 3 too, which writes the headers of `to_excel` plain ()
- `GlycoDraw`'s sticker and shadow SVGs (`as_standalone_svg`, `save_svg`, `as_markdown`, and `.svg` files with `sticker` or `shadow`) are valid XML again, so browsers draw them: since `glycorender` 0.6.0 their root carried `role="img"` twice (d564b34)

#### analysis
##### Fixed 🐛
- `get_volcano` keeps the figure's editable source in the files it saves under pandas 3 too, where it left it out with a warning, as the labels were a pandas StringArray ()
- The 'Explained by' column of `get_differential_expression`, `get_glycanova`, and `get_pvals_motifs` orders contexts whose shifts are equal but for float noise as they come, the same on every numpy and scipy release ()

### glycan_data
#### loader
##### Added ✨
- Added new curated N-glycoproteomics datasets of four CPTAC tumor cohorts, quantified per TMT sample by Glycoprotein-Notebook: `human_kidney_ccrcc_N_PMID41093273` (103 clear cell renal cell carcinomas, 80 normal adjacent tissues), `human_pancreas_pdac_N_PMID41093273` (105 pancreatic ductal adenocarcinomas, 67 normal adjacent tissues, 8 normal ducts), `human_endometrium_ucec_N_PMID41093273` (138 endometrial carcinomas, 20 normal endometria), and `human_ovary_hgsc_N_PMID41093273` (83 high-grade serous ovarian carcinomas, 23 fallopian tubes) (ca5c893)
- Large datasets live on HuggingFace (`DBojar/glycowork_datasets`, pinned to one commit): the dataset loaders list them like any other, fetch them on first use with the standard library alone, verify them against their SHA-256, and keep them in `~/.cache/glycowork` (or `GLYCOWORK_CACHE`), so the package stays small and gains no dependency (ca5c893)