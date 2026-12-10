# Changelog

## [1.12.2]
- Raised required `glycorender` version to `0.7.1`, which draws labels in Pyranova, a font with Century Gothic's metrics, wherever Century Gothic is not installed, so `GlycoDraw` drawings and `viscose` figures lay out alike on every machine, and sets a furanose's f in the true italic of the label's own font (d564b34)
- Raised required `viscose` version to `0.4.2` (d564b34)
- The documentation falls back to Pyranova wherever Century Gothic is not installed, and sets SNFG symbols inline through the Pyranova SNFG font: `<span class="snfg">Neu5Ac(a2-3)Gal(b1-4)GlcNAc</span>` shows the glycan as GlycoDraw draws it (d564b34)

### motif
#### processing
##### Added ✨

##### Changed 🔄

##### Fixed 🐛
- `canonicalize_composition` reads "Phosphate", "Sulfate", and "Sulphate" as P and S, which it kept as keys of their own (or rejected), so that such compositions in a glycan list matched no glycan (d564b34)

##### Deprecated ⚠️

#### draw
##### Fixed 🐛
- `GlycoDraw`'s sticker and shadow SVGs (`as_standalone_svg`, `save_svg`, `as_markdown`, and `.svg` files with `sticker` or `shadow`) are valid XML again, so browsers draw them: since `glycorender` 0.6.0 their root carried `role="img"` twice (d564b34)