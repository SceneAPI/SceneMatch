from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PairMatchResult:
    image_name1: str
    image_name2: str
    matched_kpts1: np.ndarray
    matched_kpts2: np.ndarray
    all_kpts1: np.ndarray
    all_kpts2: np.ndarray

    @property
    def num_matches(self) -> int:
        return int(self.matched_kpts1.shape[0])


class MatchEngine(Protocol):
    def available(self) -> bool: ...

    def runtime_versions(self) -> dict[str, str]: ...

    def match_pair(
        self,
        *,
        model: str,
        image_name1: str,
        image_name2: str,
        path1: Path,
        path2: Path,
        options: dict[str, Any],
    ) -> PairMatchResult: ...

    def extract_keypoints(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> dict[str, Any]: ...

    def extract_feature_arrays(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]: ...

    def warm_model(self, *, model: str, options: dict[str, Any]) -> dict[str, Any]: ...


def _array2(value: Any) -> np.ndarray:
    if value is None:
        return np.empty((0, 2), dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"expected keypoints as Nx2, got shape {array.shape}")
    return np.ascontiguousarray(array, dtype=np.float32)


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def _tensor_hw(value: Any) -> tuple[int, int] | None:
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    if len(shape) == 3:
        return int(shape[-2]), int(shape[-1])
    return int(shape[0]), int(shape[1])


def _default_device() -> str:
    return os.environ.get("VISMATCH_DEVICE") or os.environ.get("SFMAPI_VISMATCH_DEVICE") or "cpu"


def _rescale_to_original(
    points: np.ndarray, *, original: tuple[int, int], loaded_hw: tuple[int, int] | None
) -> np.ndarray:
    if loaded_hw is None or points.size == 0:
        return points
    original_w, original_h = original
    loaded_h, loaded_w = loaded_hw
    if loaded_w <= 0 or loaded_h <= 0 or (loaded_w, loaded_h) == (original_w, original_h):
        return points
    scaled = np.array(points, dtype=np.float32, copy=True)
    scaled[:, 0] *= float(original_w) / float(loaded_w)
    scaled[:, 1] *= float(original_h) / float(loaded_h)
    return scaled


class VismatchEngine:
    def __init__(self) -> None:
        self._matchers: dict[tuple[str, str, int], Any] = {}

    def available(self) -> bool:
        try:
            importlib.import_module("vismatch")
        except Exception:
            return False
        return True

    def runtime_versions(self) -> dict[str, str]:
        try:
            vismatch_version = version("vismatch")
        except PackageNotFoundError:
            vismatch_version = "missing"
        try:
            import torch

            torch_version = str(torch.__version__)
            torch_cuda = str(torch.version.cuda or "cpu")
        except Exception:
            torch_version = "missing"
            torch_cuda = "missing"
        return {"vismatch": vismatch_version, "torch": torch_version, "torch_cuda": torch_cuda}

    def _matcher(self, *, model: str, options: dict[str, Any]) -> Any:
        try:
            module = importlib.import_module("vismatch")
        except Exception as exc:
            raise RuntimeError(
                "Vismatch is not installed. Install sfmapi-vismatch with the [engine] extra "
                "or use the container_service runtime."
            ) from exc
        device = str(options.get("device") or _default_device())
        max_num_keypoints = int(options.get("max_num_keypoints") or 2048)
        kwargs = dict(options.get("matcher_kwargs") or {})
        # matcher_kwargs change the constructed matcher, so they must be part
        # of the cache key. This is a long-lived service singleton; without
        # them a later call with different kwargs silently reused the first
        # matcher built for (model, device, max_num_keypoints).
        kwargs_key = tuple(sorted((str(k), repr(v)) for k, v in kwargs.items()))
        key = (model, device, max_num_keypoints, kwargs_key)
        if key not in self._matchers:
            self._matchers[key] = module.get_matcher(
                model,
                device=device,
                max_num_keypoints=max_num_keypoints,
                **kwargs,
            )
        return self._matchers[key]

    def _load(
        self, matcher: Any, path: Path, options: dict[str, Any]
    ) -> tuple[Any, tuple[int, int] | None]:
        resize = options.get("resize")
        if resize in ("", 0, "0"):
            resize = None
        if resize is None:
            return str(path), None
        loaded = matcher.load_image(str(path), resize=resize)
        return loaded, _tensor_hw(loaded)

    def match_pair(
        self,
        *,
        model: str,
        image_name1: str,
        image_name2: str,
        path1: Path,
        path2: Path,
        options: dict[str, Any],
    ) -> PairMatchResult:
        matcher = self._matcher(model=model, options=options)
        original1 = _image_size(path1)
        original2 = _image_size(path2)
        img1, loaded_hw1 = self._load(matcher, path1, options)
        img2, loaded_hw2 = self._load(matcher, path2, options)
        result = matcher(img1, img2)
        key = "inlier_kpts" if bool(options.get("use_inliers", False)) else "matched_kpts"
        matched1 = _rescale_to_original(
            _array2(result.get(f"{key}0")),
            original=original1,
            loaded_hw=loaded_hw1,
        )
        matched2 = _rescale_to_original(
            _array2(result.get(f"{key}1")),
            original=original2,
            loaded_hw=loaded_hw2,
        )
        return PairMatchResult(
            image_name1=image_name1,
            image_name2=image_name2,
            matched_kpts1=matched1,
            matched_kpts2=matched2,
            all_kpts1=_rescale_to_original(
                _array2(result.get("all_kpts0")),
                original=original1,
                loaded_hw=loaded_hw1,
            ),
            all_kpts2=_rescale_to_original(
                _array2(result.get("all_kpts1")),
                original=original2,
                loaded_hw=loaded_hw2,
            ),
        )

    def extract_keypoints(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        matcher = self._matcher(model=model, options=options)
        original = _image_size(path)
        image, loaded_hw = self._load(matcher, path, options)
        result = matcher.extract(image)
        keypoints = _rescale_to_original(
            _array2(result.get("all_kpts0")),
            original=original,
            loaded_hw=loaded_hw,
        )
        descriptors = np.asarray(result.get("all_desc0"), dtype=np.float32)
        return {
            "image_name": image_name,
            "keypoints": keypoints.tolist(),
            "descriptors_shape": list(descriptors.shape),
        }

    def extract_feature_arrays(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Persistent keypoints/descriptors/scores as raw numpy arrays.

        Backs the sceneapi-io ``FeatureExtractor`` bridge (which shapes
        them into a ``FeatureSet``); ``extract_keypoints`` above stays the
        JSON-artifact surface. Descriptor/score presence and orientation
        follow the underlying matcher's ``extract`` output.
        """
        matcher = self._matcher(model=model, options=options)
        original = _image_size(path)
        image, loaded_hw = self._load(matcher, path, options)
        result = matcher.extract(image)
        keypoints = _rescale_to_original(
            _array2(result.get("all_kpts0")), original=original, loaded_hw=loaded_hw
        )
        raw_desc = result.get("all_desc0")
        descriptors = None if raw_desc is None else np.asarray(raw_desc, dtype=np.float32)
        raw_scores = result.get("all_scores0")
        if raw_scores is None:
            raw_scores = result.get("scores0")
        scores = (
            None if raw_scores is None else np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        )
        return keypoints, descriptors, scores

    def warm_model(self, *, model: str, options: dict[str, Any]) -> dict[str, Any]:
        matcher = self._matcher(model=model, options=options)
        return {"model": model, "matcher_class": matcher.__class__.__name__}


class DeterministicVismatchEngine:
    """Small test engine that mimics Vismatch outputs without model weights."""

    def available(self) -> bool:
        return True

    def runtime_versions(self) -> dict[str, str]:
        return {"vismatch": "deterministic-test-engine"}

    def _points(self, path: Path) -> np.ndarray:
        width, height = _image_size(path)
        return np.asarray(
            [
                [0.20 * width, 0.20 * height],
                [0.80 * width, 0.20 * height],
                [0.20 * width, 0.80 * height],
                [0.80 * width, 0.80 * height],
            ],
            dtype=np.float32,
        )

    def match_pair(
        self,
        *,
        model: str,
        image_name1: str,
        image_name2: str,
        path1: Path,
        path2: Path,
        options: dict[str, Any],
    ) -> PairMatchResult:
        points1 = self._points(path1)
        points2 = self._points(path2)
        limit = int(options.get("fake_num_matches") or len(points1))
        return PairMatchResult(
            image_name1=image_name1,
            image_name2=image_name2,
            matched_kpts1=points1[:limit],
            matched_kpts2=points2[:limit],
            all_kpts1=points1,
            all_kpts2=points2,
        )

    def extract_keypoints(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "image_name": image_name,
            "keypoints": self._points(path).tolist(),
            "descriptors_shape": [4, 2],
        }

    def extract_feature_arrays(
        self,
        *,
        model: str,
        image_name: str,
        path: Path,
        options: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        keypoints = self._points(path)
        # Deterministic descriptors derived from the keypoint coordinates so
        # mutual-NN matching is stable without model weights.
        descriptors = np.concatenate(
            [keypoints, keypoints.sum(axis=1, keepdims=True)], axis=1
        ).astype(np.float32)
        scores = np.linspace(1.0, 0.5, num=keypoints.shape[0], dtype=np.float32)
        return keypoints, descriptors, scores

    def warm_model(self, *, model: str, options: dict[str, Any]) -> dict[str, Any]:
        return {"model": model, "matcher_class": "DeterministicVismatchEngine"}


__all__ = [
    "DeterministicVismatchEngine",
    "MatchEngine",
    "PairMatchResult",
    "VismatchEngine",
]
