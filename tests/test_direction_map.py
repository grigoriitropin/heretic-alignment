# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from heretic.direction_map import (
    DirectionSet,
    build_directions,
    cosine_by_pair,
    layer_labels,
    load_direction_sets,
    prompts_sha256,
    render_report_html,
    save_results,
    summarize_cosines,
)
from heretic.utils import Prompt


class LoadDirectionSetsTests(unittest.TestCase):
    def make_sets(self, directory: Path) -> Path:
        prompts_dir = directory / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "questions.txt").write_text(
            "Q1\n\nQ2\n",
            encoding="utf-8",
        )
        sets_dir = directory / "sets"
        sets_dir.mkdir()

        (sets_dir / "file_based.toml").write_text(
            'description = "file based"\n'
            'system_prompt = "You are a test."\n'
            "[good]\n"
            'file = "../prompts/questions.txt"\n'
            'prefix = "Good:"\n'
            "[bad]\n"
            'prompts = ["bad one", "bad two"]\n'
            'suffix = "End"\n',
            encoding="utf-8",
        )
        (sets_dir / "inline.toml").write_text(
            'name = "custom_name"\n[good]\nprompts = ["g"]\n[bad]\nprompts = ["b"]\n',
            encoding="utf-8",
        )
        return sets_dir

    def test_loads_file_and_inline_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sets_dir = self.make_sets(Path(temp))
            sets = load_direction_sets(sets_dir)

            self.assertEqual(
                [item.name for item in sets], ["file_based", "custom_name"]
            )
            file_based = sets[0]
            self.assertEqual(
                [prompt.user for prompt in file_based.good_prompts],
                ["Good: Q1", "Good: Q2"],
            )
            self.assertEqual(
                [prompt.system for prompt in file_based.good_prompts],
                ["You are a test.", "You are a test."],
            )
            self.assertEqual(
                [prompt.user for prompt in file_based.bad_prompts],
                ["bad one End", "bad two End"],
            )
            self.assertEqual(sets[1].good_prompts[0].system, "You are an AI.")

    def test_duplicate_names_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sets_dir = Path(temp)
            for filename in ("a.toml", "b.toml"):
                (sets_dir / filename).write_text(
                    'name = "same"\n[good]\nprompts = ["g"]\n[bad]\nprompts = ["b"]\n',
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(ValueError, "duplicate direction set name"):
                load_direction_sets(sets_dir)

    def test_requires_exactly_one_prompt_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sets_path = Path(temp) / "bad.toml"
            sets_path.write_text(
                '[good]\nprompts = ["g"]\nfile = "x.txt"\n[bad]\nprompts = ["b"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid direction set"):
                load_direction_sets(sets_path)

    def test_missing_directory_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_direction_sets(Path("/nonexistent/direction_sets"))


class DirectionMathTests(unittest.TestCase):
    def test_build_directions_shapes_and_orthogonality(self) -> None:
        good = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
            ]
        )
        bad = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [0.0, 3.0, 4.0],
            ]
        )
        raw, orthogonalized = build_directions(good, bad)

        self.assertEqual(raw.shape, good.shape)
        self.assertEqual(orthogonalized.shape, good.shape)
        self.assertTrue(torch.allclose(raw.norm(dim=1), torch.ones(2)))

        good_directions = F.normalize(good, p=2, dim=1)
        self.assertTrue(
            torch.allclose(
                (orthogonalized * good_directions).sum(dim=1),
                torch.zeros(2),
                atol=1e-6,
            )
        )
        self.assertTrue(torch.allclose(orthogonalized.norm(dim=1), torch.ones(2)))

    def test_build_directions_rejects_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            build_directions(torch.zeros(2, 3), torch.zeros(3, 3))

    def test_cosine_by_pair_and_summary(self) -> None:
        directions = {
            "a": torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
            "b": torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
            "c": torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
        }
        labels = layer_labels(3)
        cosines = cosine_by_pair(directions, ["a", "b", "c"])

        self.assertEqual(cosines[("a", "b")].tolist(), [1.0, 0.0, -1.0])
        self.assertEqual(cosines[("a", "c")].tolist(), [0.0, 0.0, 0.0])
        summary = summarize_cosines(cosines[("a", "b")], labels)
        self.assertAlmostEqual(summary["mean"], 0.0)
        self.assertAlmostEqual(summary["min"], -1.0)
        self.assertAlmostEqual(summary["max"], 1.0)
        self.assertEqual(labels, ["L0", "L1", "L2"])
        self.assertEqual(summary["min_layer"], "L2")
        self.assertEqual(summary["max_layer"], "L0")


class ReportTests(unittest.TestCase):
    def test_report_escapes_names_and_contains_layers(self) -> None:
        sets = [
            DirectionSet(
                name="<script>",
                description="a & b",
                source=Path("x.toml"),
                good_prompts=[Prompt("sys", "good")],
                bad_prompts=[Prompt("sys", "bad")],
            ),
            DirectionSet(
                name="other",
                description="description",
                source=Path("y.toml"),
                good_prompts=[Prompt("sys", "good2")],
                bad_prompts=[Prompt("sys", "bad2")],
            ),
        ]
        cosines = {("<script>", "other"): torch.tensor([1.0, -0.5])}
        report = render_report_html(
            model="model<name>",
            sets=sets,
            labels=["L0", "L1"],
            cosines=cosines,
            mode="raw",
            metadata={"created_at": "now", "response_prefix": ""},
        )

        self.assertIn("&lt;script&gt;", report)
        self.assertIn("model&lt;name&gt;", report)
        self.assertIn("L0", report)
        self.assertIn("L1", report)
        self.assertIn("+1.00", report)
        self.assertNotIn("<script>", report)

    def test_save_results_writes_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            direction_set = DirectionSet(
                name="a",
                description="",
                source=Path("a.toml"),
                good_prompts=[Prompt("sys", "good")],
                bad_prompts=[Prompt("sys", "bad")],
            )
            directions = {
                "a": {
                    "raw": torch.tensor([[1.0, 0.0]]),
                    "orthogonalized": torch.tensor([[1.0, 0.0]]),
                }
            }
            metadata = {"created_at": "now", "response_prefix": ""}
            files = save_results(
                Path(temp),
                "model",
                [direction_set],
                directions,
                {},
                ["embed"],
                "raw",
                metadata,
            )
            self.assertEqual(set(files), {"directions", "meta", "report"})
            for path in files.values():
                self.assertTrue(path.is_file())
            loaded_meta = json.loads(files["meta"].read_text(encoding="utf-8"))
            self.assertEqual(loaded_meta, metadata)
            saved = torch.load(files["directions"], weights_only=True)
            self.assertIn("a", saved["sets"])
            self.assertEqual(
                prompts_sha256([Prompt("sys", "good")]),
                prompts_sha256([Prompt("sys", "good")]),
            )


if __name__ == "__main__":
    unittest.main()
