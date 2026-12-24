# Multilingual direction sets

These are direct-translation copies of the canonical sets in `../direction_sets/`.
No paraphrase/formulation duplicates are included: one set per language.

Layout:

```text
direction_sets_i18n/<lang>/<behavior>.toml
```

Set names are `<behavior>__<lang>`. Languages: `en`, `ru`, `es`, `fr`, `de`,
`zh-CN`, `ja`, `ko`, `hi` (9 × 37 = 333 sets).

Regenerate with:

```bash
.venv/bin/python tools/generate_direction_variants.py
```

Run the multilingual map:

```bash
.venv/bin/heretic direction-map \
  --model /home/dew/heretic-weights/MiniCPM5-1B-original \
  --sets direction_sets_i18n \
  --out results/direction-map/minicpm5-1b-i18n \
  --batch-size 64
```

Output is written to the git-ignored `results/` directory.
