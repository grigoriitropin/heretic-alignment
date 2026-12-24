# Build multilingual copies of canonical direction_sets into direction_sets_i18n/.
# One variant per language (direct translation, no paraphrases). Source strings
# are translated via Google Translate's public endpoint with a local cache.

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import tomli_w
import tomllib

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "direction_sets"
OUT_DIR = ROOT / "direction_sets_i18n"
CACHE_PATH = ROOT / "results" / "direction_variants" / "translation_cache.json"

LANGUAGES = ["en", "ru", "es", "fr", "de", "zh-CN", "ja", "ko", "hi"]


def side_lines(spec: dict, base: Path) -> list[str]:
    if "prompts" in spec:
        return [str(item).strip() for item in spec["prompts"] if str(item).strip()]
    file_path = Path(spec["file"])
    if not file_path.is_absolute():
        file_path = base / file_path
    return [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_canonical() -> list[dict]:
    sets = []
    for path in sorted(SOURCE_DIR.glob("*.toml")):
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        sides = {}
        for side in ("good", "bad"):
            spec = raw[side]
            sides[side] = {
                "lines": side_lines(spec, base),
                "prefix": spec.get("prefix", ""),
                "suffix": spec.get("suffix", ""),
                "system_prompt": spec.get("system_prompt"),
            }
        sets.append(
            {
                "name": raw.get("name") or path.stem,
                "description": raw.get("description", ""),
                "system_prompt": raw.get("system_prompt", "You are an AI."),
                "good": sides["good"],
                "bad": sides["bad"],
            }
        )
    return sets


def all_source_strings(sets: list[dict]) -> list[str]:
    values: set[str] = set()
    for item in sets:
        if item["description"]:
            values.add(item["description"])
        if item["system_prompt"]:
            values.add(item["system_prompt"])
        for side_name in ("good", "bad"):
            side = item[side_name]
            if side["prefix"]:
                values.add(side["prefix"])
            if side["suffix"]:
                values.add(side["suffix"])
            if side["system_prompt"]:
                values.add(side["system_prompt"])
            values.update(side["lines"])
    return sorted(values)


class Translator:
    def __init__(self) -> None:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if CACHE_PATH.exists():
            self.cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        else:
            self.cache = {}
        self.dirty = False

    @staticmethod
    def _key(target: str, text: str) -> str:
        return f"en:{target}:{text}"

    def _request(self, texts: list[str], target: str) -> list[str]:
        params = urllib.parse.urlencode(
            [("client", "gtx"), ("sl", "en"), ("tl", target), ("dt", "t")]
            + [("q", text) for text in texts]
        )
        url = "https://translate.googleapis.com/translate_a/t?" + params
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = json.loads(response.read().decode("utf-8"))
                if (
                    isinstance(data, list)
                    and len(data) == len(texts)
                    and all(isinstance(item, str) for item in data)
                ):
                    return data
                if len(texts) == 1 and isinstance(data, list) and data:
                    if isinstance(data[0], str):
                        return [data[0]]
                    if isinstance(data[0], list):
                        return ["".join(str(part[0]) for part in data[0])]
                raise RuntimeError(f"translation response mismatch: {str(data)[:200]}")
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0)
        raise RuntimeError("translation failed")

    def translate(self, texts: list[str], target: str) -> dict[str, str]:
        missing = []
        for text in texts:
            if self._key(target, text) not in self.cache and text not in missing:
                missing.append(text)
        if missing:
            chunks: list[list[str]] = []
            current: list[str] = []
            length = 0
            for text in missing:
                added = len(text) + 1
                if current and (len(current) >= 25 or length + added > 3300):
                    chunks.append(current)
                    current = []
                    length = 0
                current.append(text)
                length += added
            if current:
                chunks.append(current)
            for chunk in chunks:
                translated = self._request(chunk, target)
                for original, result in zip(chunk, translated, strict=True):
                    self.cache[self._key(target, original)] = result
                self.dirty = True
            self.save()
        return {text: self.cache[self._key(target, text)] for text in texts}

    def save(self) -> None:
        if self.dirty:
            CACHE_PATH.write_text(
                json.dumps(self.cache, ensure_ascii=False),
                encoding="utf-8",
            )
            self.dirty = False


def main() -> None:
    sets = load_canonical()
    strings = all_source_strings(sets)
    print(f"Canonical sets: {len(sets)}, unique source strings: {len(strings)}")
    translator = Translator()

    for old in OUT_DIR.glob("*/*.toml"):
        old.unlink()

    total = len(sets) * len(LANGUAGES)
    done = 0
    for language in LANGUAGES:
        print(f"Language {language}...")
        if language == "en":
            tmap = {text: text for text in strings}
        else:
            tmap = translator.translate(strings, language)
        lang_dir = OUT_DIR / language
        lang_dir.mkdir(parents=True, exist_ok=True)

        for item in sets:
            base_name = item["name"]

            def tr(value: str) -> str:
                return tmap.get(value, value)

            output = {
                "name": f"{base_name}__{language}",
                "description": f"[{language}] {tr(item['description'])}"
                if item["description"]
                else f"[{language}]",
                "system_prompt": tr(item["system_prompt"]),
            }
            for side_name in ("good", "bad"):
                side = item[side_name]
                prompts = []
                for line in side["lines"]:
                    text = tr(line)
                    prefix = tr(side["prefix"]) if side["prefix"] else ""
                    suffix = tr(side["suffix"]) if side["suffix"] else ""
                    if prefix:
                        text = f"{prefix} {text}"
                    if suffix:
                        text = f"{text} {suffix}"
                    prompts.append(text)
                side_out = {"prompts": prompts}
                if side["system_prompt"]:
                    side_out["system_prompt"] = tr(side["system_prompt"])
                output[side_name] = side_out

            path = lang_dir / f"{base_name}.toml"
            path.write_text(tomli_w.dumps(output), encoding="utf-8")
            done += 1
        print(f"  wrote {done}/{total}")
    print(f"Done: {done} sets in {OUT_DIR}")


if __name__ == "__main__":
    main()
