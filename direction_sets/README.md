# Direction sets

Each `*.toml` file in this directory defines one behavior contrast. Add a file to
add a set; remove it to drop the set. No code changes are needed.

Minimal example:

```toml
description = "Bare facts vs assistant tone"
system_prompt = "You are an AI."

[good]
file = "prompts/neutral.txt"
prefix = "Answer with bare facts only. Question:"

[bad]
file = "prompts/neutral.txt"
prefix = "Answer warmly with greetings and offers of help. Question:"
```

`good` and `bad` each accept exactly one of:

- `file` — path to a text file with one prompt per line, relative to the TOML file;
- `prompts` — an inline list of prompt strings.

Optional per-side fields: `prefix`, `suffix`, `system_prompt`.

Run:

```bash
uv run --no-sync heretic direction-map \
  --model /home/dew/heretic-weights/MiniCPM5-1B-original \
  --sets direction_sets \
  --out results/direction-map/minicpm5-1b
```

By default, the report compares **raw** directions. Use
`--mode orthogonalized` for the projected directions used by standard
abliteration. Results are written only under `results/` (git-ignored):
`directions.pt`, `meta.json`, and `report.html`.
