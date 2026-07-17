from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ImagePair:
    image_name1: str
    image_name2: str

    def as_tuple(self) -> tuple[str, str]:
        return self.image_name1, self.image_name2


def _pair_from_any(value: Any, *, index: int) -> ImagePair:
    if isinstance(value, dict):
        a = value.get("image_name1") or value.get("image1") or value.get("name1")
        b = value.get("image_name2") or value.get("image2") or value.get("name2")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        a, b = value[0], value[1]
    else:
        raise ValueError(f"pair[{index}] must be an object or two-item array")
    image_name1 = str(a or "")
    image_name2 = str(b or "")
    if not image_name1 or not image_name2 or image_name1 == image_name2:
        raise ValueError(f"pair[{index}] requires two different image names")
    return ImagePair(image_name1, image_name2)


def _read_pairs_file(path: str | Path) -> list[ImagePair]:
    pairs: list[ImagePair] = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"{path}:{line_number}: expected two image names")
        if parts[0] == parts[1]:
            raise ValueError(f"{path}:{line_number}: pair references the same image twice")
        pairs.append(ImagePair(parts[0], parts[1]))
    return pairs


def explicit_pairs_from_options(options: dict[str, Any]) -> list[ImagePair]:
    candidates: list[Any] = []
    for key in ("image_pairs", "explicit_pairs", "pairs"):
        value = options.get(key)
        if isinstance(value, list):
            candidates = value
            break

    pair_spec = options.get("pairs")
    if isinstance(pair_spec, dict):
        for key in ("image_pairs", "explicit_pairs", "pairs", "items"):
            value = pair_spec.get(key)
            if isinstance(value, list):
                candidates = value
                break
        for key in ("pairs_path", "match_list_path"):
            path = pair_spec.get(key)
            if path:
                return _read_pairs_file(path)

    for key in ("pairs_path", "match_list_path"):
        path = options.get(key)
        if path:
            return _read_pairs_file(path)

    if candidates:
        return [_pair_from_any(value, index=index) for index, value in enumerate(candidates)]
    raise ValueError("explicit matching requires image_pairs, pairs_path, or match_list_path")


def pairs_for_mode(mode: str, options: dict[str, Any], image_names: list[str]) -> list[ImagePair]:
    normalized = mode.replace("-", "_").lower()
    if normalized == "explicit":
        return explicit_pairs_from_options(options)
    if normalized == "exhaustive":
        return [ImagePair(a, b) for a, b in combinations(sorted(image_names), 2)]
    if normalized == "sequential":
        overlap = int(options.get("overlap") or options.get("window_size") or 1)
        if overlap < 1:
            raise ValueError("sequential overlap must be >= 1")
        ordered = sorted(image_names)
        pairs: list[ImagePair] = []
        for i, image_name1 in enumerate(ordered):
            for image_name2 in ordered[i + 1 : i + 1 + overlap]:
                pairs.append(ImagePair(image_name1, image_name2))
        return pairs
    raise ValueError(f"unsupported Vismatch pair mode: {mode!r}")


__all__ = ["ImagePair", "explicit_pairs_from_options", "pairs_for_mode"]
