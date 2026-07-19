"""sceneapi-io matching conformance for the native Vismatch conformers.

The non-engine tests run under CI: they drive the io Protocols with the
weight-free ``DeterministicVismatchEngine`` (the "monkeypatched engine")
and prove the Protocol shape + honest traits for both operating families
(detector-based indexed matching, detector-free coordinate matching).
The real-engine test is gated on vismatch/torch/kornia being importable
and skips otherwise, mirroring how the rest of the suite stays green
without model weights.
"""

from __future__ import annotations

import pytest
from sceneapi_io.matching import FeatureExtractor, PairMatcher
from sceneapi_io.testing import (
    assert_matcher_conformance,
    make_synthetic_feature_set,
    make_synthetic_image,
)

from sceneapi_match.vismatch.backend import VismatchBackend
from sceneapi_match.vismatch.engine import DeterministicVismatchEngine

try:
    from sceneapi.errors import CapabilityUnavailableError
except ModuleNotFoundError:  # pragma: no cover

    class CapabilityUnavailableError(RuntimeError):  # type: ignore[no-redef]
        pass


DETECTOR_BASED_MODEL = "xfeat"  # sparse_local / extractable
DETECTOR_FREE_MODEL = "romav2"  # dense / not extractable


def _det_backend(model: str | None = None) -> VismatchBackend:
    return VismatchBackend(engine=DeterministicVismatchEngine(), model=model)


class _UnavailableEngine:
    """A MatchEngine whose runtime is absent (available() is False)."""

    def available(self) -> bool:
        return False

    def runtime_versions(self) -> dict[str, str]:
        return {"vismatch": "missing"}

    def match_pair(self, **_: object) -> object:
        raise AssertionError("engine must not run when unavailable")

    def extract_keypoints(self, **_: object) -> object:
        raise AssertionError("engine must not run when unavailable")

    def extract_feature_arrays(self, **_: object) -> object:
        raise AssertionError("engine must not run when unavailable")

    def warm_model(self, **_: object) -> object:
        raise AssertionError("engine must not run when unavailable")


# ---- non-engine conformance (monkeypatched deterministic engine) ----------


def test_detector_based_protocol_shape_and_traits() -> None:
    backend = _det_backend(DETECTOR_BASED_MODEL)
    assert isinstance(backend, FeatureExtractor)
    assert isinstance(backend, PairMatcher)
    traits = backend.traits()
    assert traits.persistent_keypoints is True
    assert traits.detector_free is False


def test_detector_based_conformance() -> None:
    backend = _det_backend(DETECTOR_BASED_MODEL)
    pair = assert_matcher_conformance(backend, extractor=backend)
    assert pair.mode == "indexed"
    assert pair.indices is not None


def test_detector_free_protocol_shape_and_traits() -> None:
    backend = _det_backend(DETECTOR_FREE_MODEL)
    traits = backend.traits()
    assert traits.persistent_keypoints is False
    assert traits.detector_free is True


def test_detector_free_conformance() -> None:
    backend = _det_backend(DETECTOR_FREE_MODEL)
    pair = assert_matcher_conformance(backend)
    assert pair.mode == "coordinates"
    assert pair.coordinates_a is not None


def test_detector_free_extract_declines() -> None:
    backend = _det_backend(DETECTOR_FREE_MODEL)
    with pytest.raises(CapabilityUnavailableError):
        backend.extract(make_synthetic_image())


def test_verify_is_an_honest_decline() -> None:
    backend = _det_backend(DETECTOR_BASED_MODEL)
    pair = backend.match_pair(
        make_synthetic_feature_set(seed=1), make_synthetic_feature_set(seed=2)
    )
    with pytest.raises(CapabilityUnavailableError):
        backend.verify(pair)


def test_engine_absent_gates_extract_and_detector_free_match() -> None:
    backend = VismatchBackend(engine=_UnavailableEngine(), model=DETECTOR_BASED_MODEL)
    with pytest.raises(CapabilityUnavailableError):
        backend.extract(make_synthetic_image())
    free = VismatchBackend(engine=_UnavailableEngine(), model=DETECTOR_FREE_MODEL)
    with pytest.raises(CapabilityUnavailableError):
        free.match_pair(make_synthetic_image(seed=1), make_synthetic_image(seed=2))
    # traits stay honest with no engine, and detector-based matching is
    # pure descriptor NN (no engine needed).
    assert backend.traits().detector_free is False
    pair = backend.match_pair(
        make_synthetic_feature_set(seed=1), make_synthetic_feature_set(seed=2)
    )
    assert pair.mode == "indexed"


# ---- engine-gated real conformance (skips without weights) ----------------


def test_real_vismatch_engine_conformance() -> None:
    pytest.importorskip("vismatch")
    pytest.importorskip("torch")
    pytest.importorskip("kornia")
    backend = VismatchBackend(model=DETECTOR_BASED_MODEL)
    if not backend._engine.available():
        pytest.skip("vismatch runtime not available")
    assert_matcher_conformance(backend, extractor=backend)
