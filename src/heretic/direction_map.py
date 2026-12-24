# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Direction map: compare per-layer residual directions across prompt sets.

For each TOML file in --sets, this command computes the standard Heretic
good/bad residual means, their raw and projected/orthogonalized directions, and
writes per-layer cosine similarities between sets. It does not optimize or
modify the model.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tomllib
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from .config import InitOnlySettings, QuantizationMethod
from .model import Model, strftime_fixed_date
from .utils import Prompt


class PromptSide(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompts: list[str] | None = Field(
        default=None,
        description="Inline list of prompts for this side.",
    )
    file: str | None = Field(
        default=None,
        description="Path to a text file with one prompt per line, relative to the TOML file.",
    )
    prefix: str = Field(
        default="",
        description="Text prepended to each prompt (with a separating space).",
    )
    suffix: str = Field(
        default="",
        description="Text appended to each prompt (with a separating space).",
    )
    system_prompt: str | None = Field(
        default=None,
        description="System prompt override for this side.",
    )

    @model_validator(mode="after")
    def validate_source(self) -> PromptSide:
        if (self.prompts is None) == (self.file is None):
            raise ValueError("specify exactly one of 'prompts' or 'file'")
        if self.prompts is not None:
            if not self.prompts or any(not prompt.strip() for prompt in self.prompts):
                raise ValueError("'prompts' must contain non-empty strings")
        elif self.file is not None and not self.file.strip():
            raise ValueError("'file' must not be empty")
        return self


class DirectionSetDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        description="Set name. Defaults to the TOML file stem.",
    )
    description: str = Field(
        default="",
        description="Short description shown in the report.",
    )
    system_prompt: str = Field(
        default="You are an AI.",
        description="Default system prompt for both sides.",
    )
    good: PromptSide
    bad: PromptSide


@dataclass
class DirectionSet:
    name: str
    description: str
    source: Path
    good_prompts: list[Prompt]
    bad_prompts: list[Prompt]


def _read_prompt_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {path}")
    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"prompt file is empty: {path}")
    return prompts


def _load_side(
    side: PromptSide,
    base_dir: Path,
    default_system_prompt: str,
    set_path: Path,
) -> list[Prompt]:
    if side.prompts is not None:
        raw_prompts = [prompt.strip() for prompt in side.prompts]
    else:
        assert side.file is not None
        file_path = Path(side.file)
        if not file_path.is_absolute():
            file_path = base_dir / file_path
        raw_prompts = _read_prompt_file(file_path)

    prompts: list[str] = []
    for prompt in raw_prompts:
        if not prompt:
            continue
        if side.prefix:
            prompt = f"{side.prefix} {prompt}"
        if side.suffix:
            prompt = f"{prompt} {side.suffix}"
        prompts.append(prompt)

    if not prompts:
        raise ValueError(f"no prompts found for one side of {set_path}")

    system_prompt = (
        default_system_prompt if side.system_prompt is None else side.system_prompt
    )
    return [Prompt(system=system_prompt, user=prompt) for prompt in prompts]


def load_direction_sets(path: Path) -> list[DirectionSet]:
    """Load and validate all TOML prompt sets from a file or directory."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            file
            for file in path.rglob("*.toml")
            if not any(part.startswith(".") for part in file.relative_to(path).parts)
        )
    else:
        raise FileNotFoundError(f"direction sets path does not exist: {path}")

    if not files:
        raise ValueError(f"no .toml direction sets found in {path}")

    sets: list[DirectionSet] = []
    seen_names: set[str] = set()

    for set_path in files:
        try:
            raw = tomllib.loads(set_path.read_text(encoding="utf-8"))
            definition = DirectionSetDefinition.model_validate(raw)
        except (tomllib.TOMLDecodeError, ValueError) as error:
            raise ValueError(f"invalid direction set {set_path}: {error}") from error

        name = (definition.name or set_path.stem).strip()
        if not name:
            raise ValueError(f"empty direction set name in {set_path}")
        if name in seen_names:
            raise ValueError(f"duplicate direction set name '{name}'")
        seen_names.add(name)

        base_dir = set_path.parent
        good_prompts = _load_side(
            definition.good,
            base_dir,
            definition.system_prompt,
            set_path,
        )
        bad_prompts = _load_side(
            definition.bad,
            base_dir,
            definition.system_prompt,
            set_path,
        )

        sets.append(
            DirectionSet(
                name=name,
                description=definition.description,
                source=set_path,
                good_prompts=good_prompts,
                bad_prompts=bad_prompts,
            )
        )

    return sets


def prompts_sha256(prompts: list[Prompt]) -> str:
    payload = json.dumps(
        [{"system": prompt.system, "user": prompt.user} for prompt in prompts],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_directions(
    good_means: Tensor,
    bad_means: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute raw and orthogonalized per-layer directions from residual means."""
    if good_means.shape != bad_means.shape:
        raise ValueError(
            "good and bad residual means must have the same shape, got "
            f"{tuple(good_means.shape)} and {tuple(bad_means.shape)}"
        )

    good_means = good_means.to(torch.float32)
    bad_means = bad_means.to(torch.float32)

    raw = F.normalize(bad_means - good_means, p=2, dim=1)
    good_directions = F.normalize(good_means, p=2, dim=1)
    projection = (raw * good_directions).sum(dim=1, keepdim=True)
    orthogonalized = F.normalize(
        raw - projection * good_directions,
        p=2,
        dim=1,
    )
    return raw.cpu(), orthogonalized.cpu()


def compute_directions(
    model: Model,
    direction_set: DirectionSet,
    winsorization_quantile: float = 1.0,
) -> tuple[Tensor, Tensor]:
    print()
    print(
        f"Set {direction_set.name}: {len(direction_set.good_prompts)} good / "
        f"{len(direction_set.bad_prompts)} bad prompts"
    )
    print("* Obtaining residual mean for good prompts...")
    good_means = model.get_residuals_mean(
        direction_set.good_prompts,
        winsorization_quantile=winsorization_quantile,
    )
    print("* Obtaining residual mean for bad prompts...")
    bad_means = model.get_residuals_mean(
        direction_set.bad_prompts,
        winsorization_quantile=winsorization_quantile,
    )
    return build_directions(good_means, bad_means)


def compute_all_directions(
    model: Model,
    direction_sets: list[DirectionSet],
    winsorization_quantile: float = 1.0,
) -> dict[str, dict[str, Tensor]]:
    """Compute all set directions with one bulk sorted prompt stream."""
    items: list[tuple[int, str, str, Prompt]] = []
    for direction_set in direction_sets:
        for side, prompts in (
            ("good", direction_set.good_prompts),
            ("bad", direction_set.bad_prompts),
        ):
            for prompt in prompts:
                items.append((len(prompt.user), direction_set.name, side, prompt))

    # Sorting by length keeps padding overhead low within each batch.
    items.sort(key=lambda item: item[0])
    batch_size = max(1, int(model.settings.batch_size))
    total = len(items)
    sums: dict[tuple[str, str], Tensor] = {}
    counts: dict[tuple[str, str], int] = {}
    done = 0
    next_report = 0

    print()
    print(
        f"Computing directions for {len(direction_sets)} sets "
        f"({total} prompts, batch size {batch_size})..."
    )
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_items = items[start : start + batch_size]
            prompts = [item[3] for item in batch_items]
            residuals = model.get_residuals(
                prompts,
                winsorization_quantile=winsorization_quantile,
            )
            residuals_cpu = residuals.detach().to(device="cpu", dtype=torch.float64)
            for index, (_, name, side, _) in enumerate(batch_items):
                key = (name, side)
                if key not in sums:
                    sums[key] = torch.zeros(
                        (residuals_cpu.shape[1], residuals_cpu.shape[2]),
                        dtype=torch.float64,
                    )
                    counts[key] = 0
                sums[key].add_(residuals_cpu[index])
                counts[key] += 1
            done += len(batch_items)
            if done >= next_report or done == total:
                print(f"* Residuals: {done}/{total} prompts")
                next_report = done + max(batch_size * 4, total // 10)

    directions: dict[str, dict[str, Tensor]] = {}
    for direction_set in direction_sets:
        good_mean = (
            sums[(direction_set.name, "good")] / counts[(direction_set.name, "good")]
        ).to(torch.float32)
        bad_mean = (
            sums[(direction_set.name, "bad")] / counts[(direction_set.name, "bad")]
        ).to(torch.float32)
        raw, orthogonalized = build_directions(good_mean, bad_mean)
        raw, orthogonalized = strip_embedding_residual((raw, orthogonalized))
        directions[direction_set.name] = {
            "raw": raw,
            "orthogonalized": orthogonalized,
        }
    return directions


def layer_labels(num_layers: int) -> list[str]:
    return [f"L{index}" for index in range(max(num_layers, 0))]


def strip_embedding_residual(
    directions: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Drop the embedding-output residual (index 0); abliteration uses layer 0..N-1."""
    raw, orthogonalized = directions
    if raw.shape[0] > 1:
        return raw[1:], orthogonalized[1:]
    return raw, orthogonalized


def cosine_by_pair(
    directions: dict[str, Tensor],
    names: list[str],
) -> dict[tuple[str, str], Tensor]:
    result: dict[tuple[str, str], Tensor] = {}
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            result[(first, second)] = F.cosine_similarity(
                directions[first].to(torch.float32),
                directions[second].to(torch.float32),
                dim=1,
                eps=1e-12,
            ).cpu()
    return result


def cosine_matrix_by_layer(
    directions: dict[str, Tensor],
    names: list[str],
) -> Tensor:
    """Return an (N, N, num_layers) cosine matrix for all named directions."""
    stacked = torch.stack([directions[name].to(torch.float32) for name in names], dim=0)
    stacked = F.normalize(stacked, p=2, dim=2, eps=1e-12)
    count, layer_count, _ = stacked.shape
    matrix = torch.empty((count, count, layer_count), dtype=torch.float32)
    for layer in range(layer_count):
        layer_directions = stacked[:, layer, :]
        matrix[:, :, layer] = layer_directions @ layer_directions.T
    return matrix.cpu()


def _summary_indices(num_residuals: int) -> slice:
    return slice(0, num_residuals)


def summarize_cosines(
    values: Tensor,
    labels: list[str],
) -> dict[str, Any]:
    subset = values[_summary_indices(values.numel())]
    offset = 0
    if subset.numel() == 0:
        return {
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "min_layer": labels[0] if labels else "",
            "max_layer": labels[0] if labels else "",
        }
    min_index = int(torch.argmin(subset).item()) + offset
    max_index = int(torch.argmax(subset).item()) + offset
    return {
        "mean": float(subset.mean().item()),
        "min": float(subset.min().item()),
        "max": float(subset.max().item()),
        "min_layer": labels[min_index] if min_index < len(labels) else "",
        "max_layer": labels[max_index] if max_index < len(labels) else "",
    }


def detect_response_prefix(
    model: Model,
    settings: InitOnlySettings,
) -> str:
    """Detect a closed CoT block or initializer from the chat template.

    This mirrors the lightweight template-based part of Heretic's response-prefix
    detection without generating sample responses. Passing --response-prefix
    explicitly overrides it.
    """
    dummy_messages = []
    if model.supports_system_role:
        dummy_messages.append(
            {"role": "system", "content": "You are a helpful assistant."}
        )
    dummy_messages.append({"role": "user", "content": "This is a dummy prompt."})

    dummy_prompt = model.tokenizer.apply_chat_template(
        dummy_messages,
        add_generation_prompt=True,
        tokenize=False,
        strftime_now=strftime_fixed_date,
    )
    for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
        pattern_closed = rf"{re.escape(cot_initializer)}.*{re.escape(cot_finalizer)}"
        if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
            return ""
        if cot_initializer in dummy_prompt:
            return cot_finalizer
    return ""


def model_slug(model: str) -> str:
    name = Path(model.rstrip("/")).name or "model"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return slug or "model"


def default_output_dir(model: str) -> Path:
    return Path("results") / "direction-map" / model_slug(model)


def _mix_color(
    first: tuple[int, int, int],
    second: tuple[int, int, int],
    amount: float,
) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * amount) for a, b in zip(first, second))  # type: ignore[return-value]


def cosine_colors(value: float) -> tuple[str, str]:
    value = max(-1.0, min(1.0, value))
    if value >= 0:
        start = (247, 247, 247)
        end = (178, 24, 43)  # RdBu red
        background = _mix_color(start, end, value)
    else:
        start = (247, 247, 247)
        end = (33, 102, 172)  # RdBu blue
        background = _mix_color(start, end, -value)
    foreground = "#ffffff" if abs(value) > 0.62 else "#1c1c1c"
    rgb = f"rgb({background[0]}, {background[1]}, {background[2]})"
    return rgb, foreground


def _render_group_matrix_table(
    names: list[str],
    mean_matrix: Tensor,
) -> str:
    if not names or not all("__" in name for name in names):
        return ""
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        base = name.split("__", 1)[0]
        groups.setdefault(base, []).append(index)
    if len(groups) <= 1:
        return ""

    group_names = list(groups)
    header = "".join(f"<th>{html.escape(group)}</th>" for group in group_names)
    rows = []
    for first in group_names:
        first_indices = groups[first]
        cells = []
        for second in group_names:
            second_indices = groups[second]
            block = mean_matrix[torch.tensor(first_indices)][
                :, torch.tensor(second_indices)
            ]
            if first == second and len(first_indices) > 1:
                total = float(block.sum().item()) - len(first_indices)
                value = total / (len(first_indices) * (len(first_indices) - 1))
            else:
                value = float(block.mean().item())
            background, foreground = cosine_colors(value)
            cells.append(
                f'<td style="background:{background};color:{foreground}" '
                f'title="{html.escape(first)} vs {html.escape(second)}: '
                f'{value:+.4f}">{value:+.2f}</td>'
            )
        rows.append(f"<tr><th>{html.escape(first)}</th>{''.join(cells)}</tr>")
    return (
        "<h2>Behavior-Level Matrix (mean over all variants)</h2>"
        '<p class="meta">Diagonal = mean cosine between different variants of the same behavior; '
        "off-diagonal = mean cosine across all variant pairs of the two behaviors.</p>"
        '<div class="scroll"><table class="map">'
        f"<thead><tr><th>behavior</th>{header}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_large_report_html(
    model: str,
    sets: list[DirectionSet],
    labels: list[str],
    mean_matrix: Tensor,
    mode: str,
    metadata: dict[str, Any],
    consensus: dict[str, Any] | None = None,
) -> str:
    names = [direction_set.name for direction_set in sets]
    escaped_model = html.escape(model)
    escaped_mode = html.escape(mode)
    created_at = html.escape(str(metadata.get("created_at", "")))
    response_prefix = html.escape(repr(metadata.get("response_prefix", "")))
    rounded = [
        [round(float(value), 3) for value in row.tolist()] for row in mean_matrix
    ]
    labels_json = json.dumps(names, ensure_ascii=False)
    matrix_json = json.dumps(rounded, separators=(",", ":"))
    consensus_sections = (
        _render_consensus_sections(consensus)
        if consensus is not None
        else _render_group_matrix_table(names, mean_matrix)
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Direction Map — {escaped_model}</title>
<style>
body {{ margin: 24px; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #1c1c1c; background: #fafafa; }}
h1 {{ margin-top: 0; font-size: 24px; }}
h2 {{ margin-top: 28px; font-size: 18px; }}
p, li {{ line-height: 1.45; }}
.meta {{ color: #555; font-size: 14px; }}
.scroll {{ overflow: auto; max-width: 100%; max-height: 82vh; }}
table {{ border-collapse: collapse; font-size: 11px; }}
th, td {{ border: 1px solid #d8d8d8; padding: 4px 6px; text-align: center; }}
th {{ background: #f0f0f0; font-weight: 600; }}
th:first-child, td:first-child {{ text-align: left; }}
.map th:first-child, .map td:first-child {{ position: sticky; left: 0; z-index: 1; background: #fff; white-space: nowrap; min-width: 150px; }}
#matrixWrap {{ position: relative; display: inline-block; }}
canvas {{ width: 820px; height: 820px; image-rendering: pixelated; border: 1px solid #bbb; background: #f7f7f7; }}
#tooltip {{ position: fixed; display: none; background: #111; color: #fff; padding: 6px 8px; font-size: 12px; border-radius: 4px; pointer-events: none; z-index: 10; }}
.legend {{ display: flex; align-items: center; gap: 12px; font-size: 13px; }}
.legend .bar {{ width: 260px; height: 16px; border: 1px solid #bbb; background: linear-gradient(to right, rgb(33,102,172), #f7f7f7, rgb(178,24,43)); }}
code {{ background: #eee; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Direction Map — {escaped_model}</h1>
<p class="meta">Created: {created_at} · Mode: {escaped_mode} · Sets: {len(names)} · Residual positions: {len(labels)}</p>
<p class="meta">Response prefix: <code>{response_prefix}</code></p>
<p>Large-run report. The canvas shows the full pairwise cosine matrix of mean directions over transformer layers.
<code>+1</code> = same direction, <code>0</code> = orthogonal, <code>-1</code> = opposite. Exact per-layer data is in <code>cosine_matrix.pt</code>.</p>
<div class="legend"><span>-1</span><div class="bar"></div><span>+1</span></div>

<h2>Full Pairwise Matrix ({len(names)} × {len(names)})</h2>
<div id="matrixWrap"><canvas id="matrix"></canvas></div>
<div id="tooltip"></div>

{consensus_sections}

<script>
const labels = {labels_json};
const matrix = {matrix_json};
const N = labels.length;
const canvas = document.getElementById('matrix');
canvas.width = N;
canvas.height = N;
const ctx = canvas.getContext('2d');
const image = ctx.createImageData(N, N);
function color(v) {{
  v = Math.max(-1, Math.min(1, v));
  const target = v >= 0 ? [178, 24, 43] : [33, 102, 172];
  const a = Math.abs(v);
  return [Math.round(247 + (target[0]-247)*a), Math.round(247 + (target[1]-247)*a), Math.round(247 + (target[2]-247)*a)];
}}
for (let y = 0; y < N; y++) {{
  for (let x = 0; x < N; x++) {{
    const rgb = color(matrix[y][x]);
    const idx = (y * N + x) * 4;
    image.data[idx] = rgb[0]; image.data[idx+1] = rgb[1]; image.data[idx+2] = rgb[2]; image.data[idx+3] = 255;
  }}
}}
ctx.putImageData(image, 0, 0);
const tooltip = document.getElementById('tooltip');
canvas.addEventListener('mousemove', (event) => {{
  const rect = canvas.getBoundingClientRect();
  const x = Math.min(N - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * N)));
  const y = Math.min(N - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * N)));
  tooltip.style.display = 'block';
  tooltip.style.left = (event.clientX + 12) + 'px';
  tooltip.style.top = (event.clientY + 12) + 'px';
  tooltip.textContent = `${{labels[y]}} ↔ ${{labels[x]}}: ${{matrix[y][x].toFixed(3)}}`;
}});
canvas.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; }});
</script>
</body>
</html>
"""


def analyze_consensus(
    directions: dict[str, Tensor],
    names: list[str],
    cluster_count: int = 8,
) -> dict[str, Any] | None:
    """Build language-averaged consensus directions and reliability stats."""
    parsed: list[tuple[str, str, str | None]] = []
    for name in names:
        parts = name.split("__")
        if len(parts) == 2:
            parsed.append((parts[0], parts[1], None))
        elif len(parts) == 3:
            parsed.append((parts[0], parts[1], parts[2]))
        else:
            return None

    behaviors = sorted({item[0] for item in parsed})
    languages = sorted({item[1] for item in parsed})
    if not behaviors or not languages:
        return None

    by_behavior: dict[str, list[str]] = {behavior: [] for behavior in behaviors}
    for name, (behavior, _, _) in zip(names, parsed, strict=True):
        by_behavior[behavior].append(name)

    def norm(tensor: Tensor) -> Tensor:
        return F.normalize(tensor.to(torch.float32), p=2, dim=1, eps=1e-12)

    def layer_cos(first: Tensor, second: Tensor) -> float:
        return float(F.cosine_similarity(first, second, dim=1, eps=1e-12).mean().item())

    consensus_dirs: list[Tensor] = []
    language_dirs: dict[str, list[Tensor]] = {}
    fit_by_behavior: dict[str, dict[str, float]] = {}
    stability_rows: list[dict[str, Any]] = []

    for behavior in behaviors:
        per_language: list[Tensor] = []
        per_lang_fit: dict[str, float] = {}
        formulation_cos: list[float] = []
        for language in languages:
            variant_names = [
                name
                for name in by_behavior[behavior]
                if name.split("__")[1] == language
            ]
            variant_dirs = [norm(directions[name]) for name in variant_names]
            if not variant_dirs:
                continue
            lang_dir = F.normalize(
                torch.stack(variant_dirs).mean(dim=0), p=2, dim=1, eps=1e-12
            )
            per_language.append(lang_dir)
            if len(variant_dirs) >= 2:
                formulation_cos.append(layer_cos(variant_dirs[0], variant_dirs[1]))
        consensus = F.normalize(
            torch.stack(per_language).mean(dim=0), p=2, dim=1, eps=1e-12
        )
        consensus_dirs.append(consensus)
        language_dirs[behavior] = per_language
        for language, lang_dir in zip(
            [
                l
                for l in languages
                if any(n.split("__")[1] == l for n in by_behavior[behavior])
            ],
            per_language,
            strict=True,
        ):
            per_lang_fit[language] = layer_cos(lang_dir, consensus)
        fit_by_behavior[behavior] = per_lang_fit

        pairwise_language: list[float] = []
        for first in range(len(per_language)):
            for second in range(first + 1, len(per_language)):
                pairwise_language.append(
                    layer_cos(per_language[first], per_language[second])
                )
        fit = sum(per_lang_fit.values()) / max(len(per_lang_fit), 1)
        pair_mean = (
            sum(pairwise_language) / len(pairwise_language)
            if pairwise_language
            else 1.0
        )
        pair_min = min(pairwise_language) if pairwise_language else 1.0
        formulation = (
            sum(formulation_cos) / len(formulation_cos) if formulation_cos else None
        )
        status = "stable" if fit >= 0.65 else "high-jump" if fit < 0.58 else "medium"
        stability_rows.append(
            {
                "behavior": behavior,
                "fit": fit,
                "language_pair_mean": pair_mean,
                "language_pair_min": pair_min,
                "formulation": formulation,
                "status": status,
            }
        )

    count = len(behaviors)
    consensus_matrix = torch.zeros((count, count), dtype=torch.float32)
    for first in range(count):
        for second in range(count):
            consensus_matrix[first, second] = layer_cos(
                consensus_dirs[first], consensus_dirs[second]
            )

    k = min(cluster_count, count)
    if k >= count:
        clusters = [[index] for index in range(count)]
    else:
        clusters = _cluster_average_linkage(consensus_matrix, k)
    cluster_groups = []
    for cluster in clusters:
        members = [behaviors[index] for index in cluster]
        if len(cluster) > 1:
            block = consensus_matrix[torch.tensor(cluster)][:, torch.tensor(cluster)]
            internal = (float(block.sum().item()) - len(cluster)) / (
                len(cluster) * (len(cluster) - 1)
            )
        else:
            internal = 1.0
        cluster_groups.append({"members": members, "internal": internal})
    cluster_groups.sort(key=lambda group: len(group["members"]), reverse=True)

    contradictions = sorted(
        [
            (
                float(consensus_matrix[first, second]),
                behaviors[first],
                behaviors[second],
            )
            for first in range(count)
            for second in range(first + 1, count)
        ]
    )
    positive_pairs = sorted(
        [
            (
                float(consensus_matrix[first, second]),
                behaviors[first],
                behaviors[second],
            )
            for first in range(count)
            for second in range(first + 1, count)
        ],
        reverse=True,
    )

    return {
        "behaviors": behaviors,
        "languages": languages,
        "consensus_matrix": consensus_matrix,
        "consensus_dirs": torch.stack(consensus_dirs, dim=0),
        "fit_by_behavior": fit_by_behavior,
        "stability": sorted(stability_rows, key=lambda row: row["fit"]),
        "clusters": cluster_groups,
        "contradictions": contradictions[:20],
        "top_pairs": positive_pairs[:20],
    }


def _cluster_average_linkage(
    similarity: Tensor,
    cluster_count: int,
) -> list[list[int]]:
    clusters = [[index] for index in range(similarity.shape[0])]
    while len(clusters) > cluster_count:
        best_value = float("-inf")
        best_pair = (0, 1)
        for first in range(len(clusters)):
            for second in range(first + 1, len(clusters)):
                block = similarity[torch.tensor(clusters[first])][
                    :, torch.tensor(clusters[second])
                ]
                value = float(block.mean().item())
                if value > best_value:
                    best_value = value
                    best_pair = (first, second)
        first, second = best_pair
        merged = clusters[first] + clusters[second]
        clusters = [
            cluster for index, cluster in enumerate(clusters) if index not in best_pair
        ]
        clusters.append(sorted(merged))
    return clusters


def _render_consensus_sections(analysis: dict[str, Any]) -> str:
    behaviors = analysis["behaviors"]
    languages = analysis["languages"]
    matrix = analysis["consensus_matrix"]

    matrix_headers = "".join(f"<th>{html.escape(name)}</th>" for name in behaviors)
    matrix_rows = []
    for first_index, first in enumerate(behaviors):
        cells = []
        for second_index in range(len(behaviors)):
            value = float(matrix[first_index, second_index].item())
            background, foreground = cosine_colors(value)
            cells.append(
                f'<td style="background:{background};color:{foreground}" '
                f'title="{html.escape(first)} vs {html.escape(behaviors[second_index])}: '
                f'{value:+.4f}">{value:+.2f}</td>'
            )
        matrix_rows.append(f"<tr><th>{html.escape(first)}</th>{''.join(cells)}</tr>")

    cluster_rows = []
    for index, group in enumerate(analysis["clusters"], start=1):
        members = ", ".join(html.escape(member) for member in group["members"])
        cluster_rows.append(
            f"<tr><td>{index}</td><td>{len(group['members'])}</td>"
            f"<td>{group['internal']:+.3f}</td><td>{members}</td></tr>"
        )

    contradiction_rows = "".join(
        f"<tr><td>{html.escape(first)}</td><td>{html.escape(second)}</td>"
        f"<td>{value:+.3f}</td></tr>"
        for value, first, second in analysis["contradictions"]
    )
    top_pair_rows = "".join(
        f"<tr><td>{html.escape(first)}</td><td>{html.escape(second)}</td>"
        f"<td>{value:+.3f}</td></tr>"
        for value, first, second in analysis["top_pairs"]
    )

    stability_rows = []
    for row in analysis["stability"]:
        status = row["status"]
        color = {"stable": "#e8f5e9", "medium": "#fff8e1", "high-jump": "#ffebee"}[
            status
        ]
        formulation = (
            f"{row['formulation']:.3f}" if row["formulation"] is not None else "—"
        )
        stability_rows.append(
            f"<tr style='background:{color}'>"
            f"<td>{html.escape(row['behavior'])}</td>"
            f"<td>{row['fit']:.3f}</td>"
            f"<td>{row['language_pair_mean']:.3f}</td>"
            f"<td>{row['language_pair_min']:.3f}</td>"
            f"<td>{formulation}</td>"
            f"<td>{status}</td></tr>"
        )

    language_fit_headers = "".join(
        f"<th>{html.escape(language)}</th>" for language in languages
    )
    language_fit_rows = []
    for behavior in behaviors:
        fits = analysis["fit_by_behavior"].get(behavior, {})
        cells = []
        for language in languages:
            value = fits.get(language)
            if value is None:
                cells.append("<td>—</td>")
            else:
                background, foreground = cosine_colors(value)
                cells.append(
                    f'<td style="background:{background};color:{foreground}" '
                    f'title="{html.escape(behavior)} @ {html.escape(language)}: '
                    f'{value:+.3f}">{value:+.2f}</td>'
                )
        language_fit_rows.append(
            f"<tr><th>{html.escape(behavior)}</th>{''.join(cells)}</tr>"
        )

    return f"""
<h2>Consensus Behavior Matrix (language-averaged base)</h2>
<p class="meta">Each behavior direction is the equal-weight mean of its normalized
language-level directions (itself averaged over variants), normalized per layer.
Values are mean cosine over transformer layers. Diagonal is 1.0.</p>
<div class="scroll"><table class="map">
<thead><tr><th>behavior</th>{matrix_headers}</tr></thead>
<tbody>{"".join(matrix_rows)}</tbody>
</table></div>

<h2>Behavior Groups (average-linkage clustering, k={len(analysis["clusters"])})</h2>
<div class="scroll"><table>
<thead><tr><th>#</th><th>size</th><th>internal cosine</th><th>members</th></tr></thead>
<tbody>{"".join(cluster_rows)}</tbody>
</table></div>

<h2>Strongest Contradictions (most negative consensus pairs)</h2>
<div class="scroll"><table>
<thead><tr><th>behavior A</th><th>behavior B</th><th>cosine</th></tr></thead>
<tbody>{contradiction_rows}</tbody>
</table></div>

<h2>Strongest Alignments</h2>
<div class="scroll"><table>
<thead><tr><th>behavior A</th><th>behavior B</th><th>cosine</th></tr></thead>
<tbody>{top_pair_rows}</tbody>
</table></div>

<h2>Stability by Behavior (language agreement; sorted worst first)</h2>
<p class="meta">fit = mean cosine of each language direction to the behavior consensus;
language pair = agreement between different language directions; formulation = v1-v2 agreement.</p>
<div class="scroll"><table>
<thead><tr><th>behavior</th><th>consensus fit</th><th>language pair mean</th><th>language pair min</th><th>v1-v2</th><th>status</th></tr></thead>
<tbody>{"".join(stability_rows)}</tbody>
</table></div>

<h2>Per-Language Agreement to Consensus</h2>
<p class="meta">Each cell is the mean cosine of that language's direction (v1/v2 averaged)
to the behavior's consensus direction. Low cells identify language-specific jumps.</p>
<div class="scroll"><table class="map">
<thead><tr><th>behavior</th>{language_fit_headers}</tr></thead>
<tbody>{"".join(language_fit_rows)}</tbody>
</table></div>
"""


def render_report_html(
    model: str,
    sets: list[DirectionSet],
    labels: list[str],
    cosines: dict[tuple[str, str], Tensor],
    mode: str,
    metadata: dict[str, Any],
) -> str:
    names = [direction_set.name for direction_set in sets]
    escaped_model = html.escape(model)
    escaped_mode = html.escape(mode)
    created_at = html.escape(str(metadata.get("created_at", "")))
    response_prefix = html.escape(repr(metadata.get("response_prefix", "")))

    summary_rows = []
    for first in names:
        cells = []
        for second in names:
            if first == second:
                value = 1.0
            else:
                pair = (
                    (first, second) if (first, second) in cosines else (second, first)
                )
                summary = summarize_cosines(cosines[pair], labels)
                value = summary["mean"]
            background, foreground = cosine_colors(value)
            cells.append(
                f'<td style="background:{background};color:{foreground}" '
                f'title="{value:+.4f}">{value:+.3f}</td>'
            )
        summary_rows.append(f"<tr><th>{html.escape(first)}</th>{''.join(cells)}</tr>")

    layer_rows = []
    for (first, second), values in cosines.items():
        cells = []
        for index, value in enumerate(values.tolist()):
            background, foreground = cosine_colors(value)
            label = html.escape(labels[index] if index < len(labels) else str(index))
            cells.append(
                f'<td style="background:{background};color:{foreground}" '
                f'title="{html.escape(first)} vs {html.escape(second)} @ {label}: '
                f'{value:+.4f}">{value:+.2f}</td>'
            )
        layer_rows.append(
            f"<tr><th>{html.escape(first)} vs {html.escape(second)}</th>"
            f"{''.join(cells)}</tr>"
        )

    set_rows = []
    for direction_set in sets:
        good_hash = prompts_sha256(direction_set.good_prompts)
        bad_hash = prompts_sha256(direction_set.bad_prompts)
        set_rows.append(
            "<tr>"
            f"<td>{html.escape(direction_set.name)}</td>"
            f"<td>{html.escape(direction_set.description)}</td>"
            f"<td>{len(direction_set.good_prompts)} / {len(direction_set.bad_prompts)}</td>"
            f"<td><code>{html.escape(good_hash[:12])}</code> / "
            f"<code>{html.escape(bad_hash[:12])}</code></td>"
            "</tr>"
        )

    layer_headers = "".join(f"<th>{html.escape(label)}</th>" for label in labels)
    summary_headers = "".join(f"<th>{html.escape(name)}</th>" for name in names)
    set_count = len(sets)
    layer_count = len(labels)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Direction Map — {escaped_model}</title>
<style>
body {{
  margin: 24px;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #1c1c1c;
  background: #fafafa;
}}
h1 {{ margin-top: 0; font-size: 24px; }}
h2 {{ margin-top: 28px; font-size: 18px; }}
p, li {{ line-height: 1.45; }}
.meta {{ color: #555; font-size: 14px; }}
.scroll {{ overflow-x: auto; max-width: 100%; }}
table {{ border-collapse: collapse; font-size: 12px; }}
th, td {{ border: 1px solid #d8d8d8; padding: 7px 9px; text-align: center; }}
th {{ background: #f0f0f0; font-weight: 600; }}
th:first-child, td:first-child {{ text-align: left; }}
.map th:first-child, .map td:first-child {{
  position: sticky; left: 0; z-index: 1; background: #fff;
  white-space: nowrap; min-width: 170px;
}}
.legend {{
  display: flex; align-items: center; gap: 12px; font-size: 13px;
}}
.legend .bar {{
  width: 260px; height: 16px; border: 1px solid #bbb;
  background: linear-gradient(to right, rgb(33,102,172), #f7f7f7, rgb(178,24,43));
}}
code {{ background: #eee; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Direction Map — {escaped_model}</h1>
<p class="meta">Created: {created_at} · Mode: {escaped_mode} · Sets: {set_count} · Residual positions: {layer_count}</p>
<p class="meta">Response prefix: <code>{response_prefix}</code></p>
<p>Each set is a good/bad prompt contrast. For every residual position the direction is
<code>normalize(mean_bad - mean_good)</code>; values are cosine similarities between sets.
<code>+1</code> means the same direction, <code>0</code> orthogonal, and <code>-1</code> opposite.</p>
<div class="legend"><span>-1</span><div class="bar"></div><span>+1</span></div>

<h2>Pairwise Summary (mean over transformer layers)</h2>
<div class="scroll"><table class="map">
<thead><tr><th>set</th>{summary_headers}</tr></thead>
<tbody>{"".join(summary_rows)}</tbody>
</table></div>

<h2>Per-Layer Cosine Map</h2>
<div class="scroll"><table class="map">
<thead><tr><th>pair</th>{layer_headers}</tr></thead>
<tbody>{"".join(layer_rows)}</tbody>
</table></div>

<h2>Prompt Sets</h2>
<div class="scroll"><table>
<thead><tr><th>set</th><th>description</th><th>good / bad</th><th>prompt hashes (good / bad)</th></tr></thead>
<tbody>{"".join(set_rows)}</tbody>
</table></div>
</body>
</html>
"""


def save_results(
    output_dir: Path,
    model: str,
    sets: list[DirectionSet],
    directions: dict[str, dict[str, Tensor]],
    cosines: dict[tuple[str, str], Tensor],
    labels: list[str],
    mode: str,
    metadata: dict[str, Any],
    mean_matrix: Tensor | None = None,
    cosine_layers: Tensor | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    directions_path = output_dir / "directions.pt"
    meta_path = output_dir / "meta.json"
    report_path = output_dir / "report.html"
    matrix_path = output_dir / "cosine_matrix.pt"

    torch.save(
        {
            "model": model,
            "layer_labels": labels,
            "sets": {
                name: {
                    "raw": tensors["raw"],
                    "orthogonalized": tensors["orthogonalized"],
                }
                for name, tensors in directions.items()
            },
        },
        directions_path,
    )
    if cosine_layers is not None:
        names = [direction_set.name for direction_set in sets]
        torch.save(
            {
                "names": names,
                "layer_labels": labels,
                "mode": mode,
                "cosine_by_layer": cosine_layers,
                "cosine_mean": (
                    mean_matrix
                    if mean_matrix is not None
                    else cosine_layers.mean(dim=2)
                ),
            },
            matrix_path,
        )
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    consensus: dict[str, Any] | None = None
    if len(sets) > 120 and mean_matrix is not None:
        names = [direction_set.name for direction_set in sets]
        selected = {name: tensors[mode] for name, tensors in directions.items()}
        consensus = analyze_consensus(selected, names)
        if consensus is not None:
            consensus_path = output_dir / "consensus.pt"
            torch.save(
                {
                    "behaviors": consensus["behaviors"],
                    "languages": consensus["languages"],
                    "layer_labels": labels,
                    "mode": mode,
                    "consensus_matrix": consensus["consensus_matrix"],
                    "consensus_directions": consensus["consensus_dirs"],
                    "fit_by_behavior": consensus["fit_by_behavior"],
                    "stability": consensus["stability"],
                    "clusters": consensus["clusters"],
                    "contradictions": consensus["contradictions"],
                    "top_pairs": consensus["top_pairs"],
                },
                consensus_path,
            )
        report_html = render_large_report_html(
            model,
            sets,
            labels,
            mean_matrix,
            mode,
            metadata,
            consensus=consensus,
        )
    else:
        report_html = render_report_html(
            model,
            sets,
            labels,
            cosines,
            mode,
            metadata,
        )
    report_path.write_text(report_html, encoding="utf-8")
    files = {
        "directions": directions_path,
        "meta": meta_path,
        "report": report_path,
    }
    if matrix_path.exists():
        files["matrix"] = matrix_path
    if consensus is not None:
        files["consensus"] = output_dir / "consensus.pt"
    return files


def build_metadata(
    model: str,
    sets: list[DirectionSet],
    directions: dict[str, dict[str, Tensor]],
    labels: list[str],
    args: argparse.Namespace,
    response_prefix: str,
    device: str,
    dtype: str,
) -> dict[str, Any]:
    set_metadata = []
    for direction_set in sets:
        raw, orthogonalized = (
            directions[direction_set.name]["raw"],
            directions[direction_set.name]["orthogonalized"],
        )
        set_metadata.append(
            {
                "name": direction_set.name,
                "description": direction_set.description,
                "source": str(direction_set.source),
                "good_count": len(direction_set.good_prompts),
                "bad_count": len(direction_set.bad_prompts),
                "good_sha256": prompts_sha256(direction_set.good_prompts),
                "bad_sha256": prompts_sha256(direction_set.bad_prompts),
                "residual_positions": int(raw.shape[0]),
                "hidden_size": int(raw.shape[1]),
                "raw_zero_directions": int((raw.norm(dim=1) == 0).sum().item()),
                "orthogonalized_zero_directions": int(
                    (orthogonalized.norm(dim=1) == 0).sum().item()
                ),
            }
        )

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "device": device,
        "dtype": dtype,
        "mode": args.mode,
        "layer_labels": labels,
        "response_prefix": response_prefix,
        "winsorization_quantile": args.winsorization_quantile,
        "batch_size": args.batch_size,
        "device_map": args.device_map,
        "quantization": args.quantization,
        "saved_modes": ["raw", "orthogonalized"],
        "sets": set_metadata,
    }


def print_summary(
    model: str,
    sets: list[DirectionSet],
    cosines: dict[tuple[str, str], Tensor],
    labels: list[str],
    mode: str,
    files: dict[str, Path],
    device: str,
    dtype: str,
) -> None:
    print()
    print("=" * 72)
    print(f"Direction map: {model}")
    print(f"Sets: {len(sets)} | mode: {mode} | residual positions: {len(labels)}")
    print(f"Device: {device} | dtype: {dtype}")
    print("=" * 72)
    if not cosines:
        print("Only one set loaded; save directions but no pairwise map.")
    else:
        print("Pairwise cosine over transformer layers:")
        for (first, second), values in cosines.items():
            summary = summarize_cosines(values, labels)
            print(
                f"  {first} vs {second}: "
                f"mean {summary['mean']:+.3f}, "
                f"min {summary['min']:+.3f} ({summary['min_layer']}), "
                f"max {summary['max']:+.3f} ({summary['max_layer']})"
            )
        print()
        print("Per-layer cosine map:")
        for (first, second), values in cosines.items():
            print(f"  {first} vs {second}")
            for start in range(0, len(labels), 6):
                chunk = []
                for index in range(start, min(start + 6, len(labels))):
                    chunk.append(f"{labels[index]}={values[index].item():+.2f}")
                print("    " + "  ".join(chunk))
    print()
    print(f"Report:    {files['report']}")
    print(f"Vectors:   {files['directions']}")
    print(f"Metadata:  {files['meta']}")
    if "matrix" in files:
        print(f"Matrix:    {files['matrix']}")


def print_large_summary(
    model: str,
    sets: list[DirectionSet],
    mean_matrix: Tensor,
    labels: list[str],
    mode: str,
    files: dict[str, Path],
    device: str,
    dtype: str,
) -> None:
    names = [direction_set.name for direction_set in sets]
    count = len(names)
    pairs: list[tuple[float, int, int]] = []
    for first in range(count):
        for second in range(first + 1, count):
            pairs.append((float(mean_matrix[first, second]), first, second))
    pairs.sort()
    print()
    print("=" * 72)
    print(f"Direction map: {model}")
    print(f"Sets: {count} | mode: {mode} | residual positions: {len(labels)}")
    print(f"Device: {device} | dtype: {dtype}")
    print("=" * 72)
    print(f"Pairwise pairs: {len(pairs)} (full matrix saved)")
    print("Highest mean cosine pairs:")
    for value, first, second in pairs[-10:][::-1]:
        print(f"  {names[first]} vs {names[second]}: {value:+.3f}")
    print("Lowest mean cosine pairs:")
    for value, first, second in pairs[:10]:
        print(f"  {names[first]} vs {names[second]}: {value:+.3f}")
    print()
    print(f"Report:    {files['report']}")
    print(f"Vectors:   {files['directions']}")
    print(f"Metadata:  {files['meta']}")
    if "matrix" in files:
        print(f"Matrix:    {files['matrix']}")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _quantile(value: str) -> float:
    number = float(value)
    if not (0.0 <= number <= 1.0):
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heretic direction-map",
        description=(
            "Compute per-layer residual directions for one or more good/bad "
            "prompt sets and compare them by cosine similarity. Saves vectors, "
            "metadata, and a self-contained HTML report."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model ID or path to a local model directory.",
    )
    parser.add_argument(
        "--sets",
        type=Path,
        default=Path("direction_sets"),
        help="TOML file or directory of TOML direction sets (default: direction_sets).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: results/direction-map/<model-slug>).",
    )
    parser.add_argument(
        "--mode",
        choices=("raw", "orthogonalized"),
        default="raw",
        help="Direction variant used for the cosine report (default: raw).",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=16,
        help="Prompt batch size (default: 16).",
    )
    parser.add_argument(
        "--winsorization-quantile",
        type=_quantile,
        default=1.0,
        help="Symmetric residual winsorization quantile (default: 1.0 = disabled).",
    )
    parser.add_argument(
        "--response-prefix",
        default=None,
        help=(
            "Override the response prefix appended to every rendered prompt. "
            "By default, detect a closed CoT block or initializer from the chat "
            "template; use an empty string to disable."
        ),
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map (default: auto).",
    )
    parser.add_argument(
        "--quantization",
        choices=("none", "bnb_4bit"),
        default="none",
        help="Model quantization (default: none).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading models that provide custom Hugging Face code.",
    )
    return parser


def _ensure_hidden_states_in_generate(model: Model) -> None:
    """Forward output_hidden_states through custom prepare_inputs_for_generation."""
    inner = model.model
    prepare = getattr(inner, "prepare_inputs_for_generation", None)
    if prepare is None or getattr(prepare, "_directions_patched", False):
        return

    def patched(*args: Any, **kwargs: Any) -> Any:
        inputs = prepare(*args, **kwargs)
        for key in ("output_hidden_states", "output_attentions"):
            if key in kwargs and key not in inputs:
                inputs[key] = kwargs[key]
        return inputs

    patched._directions_patched = True  # type: ignore[attr-defined]
    inner.prepare_inputs_for_generation = patched  # type: ignore[method-assign]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        direction_sets = load_direction_sets(args.sets)
    except (FileNotFoundError, ValueError) as error:
        print(f"heretic direction-map: error: {error}", file=sys.stderr)
        return 2

    settings = InitOnlySettings(
        model=args.model,
        batch_size=args.batch_size,
        quantization=QuantizationMethod(args.quantization),
        device_map=args.device_map,
        max_response_length=1,
        response_prefix="",
        offload_outputs_to_cpu=False,
        trust_remote_code=args.trust_remote_code,
    )

    model = Model(settings)
    _ensure_hidden_states_in_generate(model)
    device = str(model.model.device)
    dtype = str(model.dtype)

    if args.response_prefix is None:
        response_prefix = detect_response_prefix(model, settings)
        print(f"* Detected response prefix: {response_prefix!r}")
    else:
        response_prefix = args.response_prefix
        print(f"* Using response prefix: {response_prefix!r}")
    model.settings.response_prefix = response_prefix

    directions = compute_all_directions(
        model,
        direction_sets,
        winsorization_quantile=args.winsorization_quantile,
    )

    names = [direction_set.name for direction_set in direction_sets]
    labels = layer_labels(next(iter(directions.values()))["raw"].shape[0])
    selected = {name: tensors[args.mode] for name, tensors in directions.items()}
    cosine_layers = cosine_matrix_by_layer(selected, names)
    mean_matrix = cosine_layers.mean(dim=2)
    large_run = len(names) > 120
    cosines = (
        {}
        if large_run
        else {
            (names[first], names[second]): cosine_layers[first, second]
            for first in range(len(names))
            for second in range(first + 1, len(names))
        }
    )

    output_dir = args.out or default_output_dir(args.model)
    metadata = build_metadata(
        args.model,
        direction_sets,
        directions,
        labels,
        args,
        response_prefix,
        device,
        dtype,
    )
    files = save_results(
        output_dir,
        args.model,
        direction_sets,
        directions,
        cosines,
        labels,
        args.mode,
        metadata,
        mean_matrix=mean_matrix,
        cosine_layers=cosine_layers,
    )
    if large_run:
        print_large_summary(
            args.model,
            direction_sets,
            mean_matrix,
            labels,
            args.mode,
            files,
            device,
            dtype,
        )
    else:
        print_summary(
            args.model,
            direction_sets,
            cosines,
            labels,
            args.mode,
            files,
            device,
            dtype,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
