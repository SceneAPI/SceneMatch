"""sceneapi-io matching conformance for the hloc runner-surface adapters.

hloc is subprocess + HDF5 shaped and engine-heavy, so the non-engine
test drives the io Protocols with the runner/HDF5 seams overridden
(``_run_extract`` / ``_load_features`` / ``_run_match`` returning canned
arrays) — the "monkeypatched engine" that proves the Protocol shape +
persistent-keypoint traits without a checkout. The real-engine test is
gated on the hloc submodule + h5py + torch and skips otherwise, mirroring
the existing hloc tests' skip semantics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sceneapi_io.matching import FeatureExtractor, PairMatcher
from sceneapi_io.testing import (
    assert_matcher_conformance,
    make_synthetic_feature_set,
    make_synthetic_image,
)

from sceneapi_match.hloc.backend import HlocBackend
from sceneapi_match.hloc.io_conformer import HlocFeatureExtractor, HlocPairMatcher

try:
    from sceneapi.errors import CapabilityUnavailableError
except ModuleNotFoundError:  # pragma: no cover

    class CapabilityUnavailableError(RuntimeError):  # type: ignore[no-redef]
        pass


HLOC_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "hloc"


# ---- non-engine conformance (runner/HDF5 seams overridden) ----------------


class _FakeHlocExtractor(HlocFeatureExtractor):
    def _require_root(self, capability: str) -> Path:
        return Path(".")

    def _run_extract(self, image_dir: Path, name: str) -> Path:
        return Path("features.h5")

    def _load_features(self, feature_path: Path, name: str):
        keypoints = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]], dtype=np.float32)
        descriptors = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)  # hloc (D, N)
        scores = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
        return keypoints, descriptors, scores


class _FakeHlocMatcher(HlocPairMatcher):
    def _require_root(self, capability: str) -> Path:
        return Path(".")

    def _run_match(self, a, b):
        count = min(len(a), len(b))
        indices = np.stack([np.arange(count), np.arange(count)], axis=1).astype(np.int64)
        scores = np.ones(count, dtype=np.float32)
        return indices, scores


def test_hloc_adapters_protocol_shape_and_traits() -> None:
    extractor = _FakeHlocExtractor()
    matcher = _FakeHlocMatcher()
    assert isinstance(extractor, FeatureExtractor)
    assert isinstance(matcher, PairMatcher)
    traits = matcher.traits()
    assert traits.persistent_keypoints is True
    assert traits.detector_free is False


def test_hloc_adapters_conformance_with_faked_runner() -> None:
    extractor = _FakeHlocExtractor()
    matcher = _FakeHlocMatcher()
    pair = assert_matcher_conformance(matcher, extractor=extractor)
    assert pair.mode == "indexed"
    assert pair.indices is not None


def test_hloc_feature_shaping_transposes_descriptors() -> None:
    # hloc stores descriptors (D, N); the adapter returns FeatureSet (N, D)
    feature_set = _FakeHlocExtractor().extract(make_synthetic_image())
    assert len(feature_set) == 4
    assert feature_set.descriptors is not None
    assert feature_set.descriptors.shape == (4, 3)


# ---- engine-absent 501 semantics ------------------------------------------


def test_hloc_501_when_checkout_missing(tmp_path: Path) -> None:
    backend = HlocBackend(root=tmp_path)  # not an hloc checkout -> _find_root None
    assert backend._find_root() is None
    extractor = HlocFeatureExtractor(backend)
    matcher = HlocPairMatcher(backend)
    with pytest.raises(CapabilityUnavailableError):
        extractor.extract(make_synthetic_image())
    with pytest.raises(CapabilityUnavailableError):
        matcher.match_pair(make_synthetic_feature_set(seed=1), make_synthetic_feature_set(seed=2))
    # traits stay honest even with no checkout
    assert matcher.traits().persistent_keypoints is True
    assert matcher.traits().detector_free is False


# ---- engine-gated real conformance (skips without the submodule/deps) -----


def test_real_hloc_adapters_conformance() -> None:
    if not (HLOC_ROOT / "hloc").is_dir():
        pytest.skip("third_party/hloc submodule not initialized (git submodule update --init)")
    pytest.importorskip("h5py")
    pytest.importorskip("torch")
    backend = HlocBackend()
    if backend._find_root() is None:
        pytest.skip("hloc checkout not resolvable")
    extractor = HlocFeatureExtractor(backend, feature_type="superpoint")
    matcher = HlocPairMatcher(backend, matcher="superglue")
    assert_matcher_conformance(matcher, extractor=extractor)
