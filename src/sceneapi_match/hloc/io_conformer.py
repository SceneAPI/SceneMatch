"""sceneapi-io matching conformers over the hloc runner surface.

hloc is subprocess + HDF5 shaped (``runner.py`` drives the upstream
``hloc.extract_features`` / ``hloc.match_features`` modules, which write
per-image feature files and per-pair match files in HDF5). These
adapters wrap that surface into the neutral sceneapi-io
:class:`~sceneapi_io.matching.FeatureExtractor` /
:class:`~sceneapi_io.matching.PairMatcher` Protocols:

* :class:`HlocFeatureExtractor` runs feature extraction over one image
  and reads the HDF5 feature file back into a :class:`FeatureSet`.
* :class:`HlocPairMatcher` writes two FeatureSets into an hloc-format
  feature file, runs the sparse matcher over the single pair, and reads
  the ``matches0`` index array back into a :class:`PairCorrespondences`.

hloc's local features (SuperPoint / DISK / ALIKED / ...) are
detector-based with persistent per-image keypoints, so the matcher's
traits are ``persistent_keypoints=True, detector_free=False`` and it
matches ``FeatureSet`` operands into ``"indexed"`` correspondences.

Engine-absent behavior mirrors the rest of the hloc backend and its
tests: when the hloc checkout can't be located every operation raises
:class:`CapabilityUnavailableError` (a 501), and the conformance test
skips exactly as the other hloc tests do. The subprocess/HDF5 seams
(``_run_extract`` / ``_load_features`` / ``_run_match``) are overridable
so the Protocol shape + traits are provable without the engine.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sceneapi.errors import CapabilityUnavailableError
except ModuleNotFoundError:  # pragma: no cover - allows adapter tests without sceneapi installed

    class CapabilityUnavailableError(RuntimeError):  # type: ignore[no-redef]
        def __init__(self, *, capability: str, reason: str = "") -> None:
            super().__init__(reason or capability)


from .backend import SPARSE_MATCHER_CAPABILITY_CONFIGS, HlocBackend

_PAIR_NAME_A = "image0"
_PAIR_NAME_B = "image1"


class _HlocAdapterBase:
    """Shared hloc-checkout gating for the io conformers."""

    def __init__(
        self,
        backend: HlocBackend | None = None,
        *,
        feature_type: str = "superpoint",
        matcher: str = "superglue",
    ) -> None:
        self._backend = backend if backend is not None else HlocBackend()
        self._feature_type = feature_type
        self._matcher = matcher

    def _require_root(self, capability: str) -> Path:
        root = self._backend._find_root()
        if root is None:
            raise CapabilityUnavailableError(
                capability=capability,
                reason=(
                    "hloc checkout not found. Run `git submodule update --init "
                    "--recursive` and set SFMAPI_HLOC_ROOT if needed."
                ),
            )
        return root


class HlocFeatureExtractor(_HlocAdapterBase):
    """The io :class:`FeatureExtractor` over hloc's ``extract_features``."""

    def extract(self, image: Any, *, options: Any = None) -> Any:
        self._require_root("features.extract")
        name, image_dir, cleanup = _stage_image(image)
        try:
            feature_path = self._run_extract(image_dir, name)
            keypoints, descriptors, scores = self._load_features(feature_path, name)
        finally:
            cleanup()
        return _build_feature_set(keypoints, descriptors, scores)

    def _run_extract(self, image_dir: Path, name: str) -> Path:
        """Run hloc feature extraction over ``name``; return the HDF5 path."""
        result = self._backend.extract_features(
            database_path=image_dir / "database.db",
            image_root=image_dir,
            image_list=[name],
            options={"type": self._feature_type},
        )
        return Path(result["feature_path"])

    def _load_features(
        self, feature_path: Path, name: str
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        return _read_feature_h5(feature_path, name)


class HlocPairMatcher(_HlocAdapterBase):
    """The io :class:`PairMatcher` over hloc's ``match_features``.

    Detector-based: matches two :class:`FeatureSet` operands into indexed
    correspondences (``persistent_keypoints=True, detector_free=False``).
    """

    def traits(self) -> Any:
        from sceneapi_io.matching import MatcherTraits

        return MatcherTraits(persistent_keypoints=True, detector_free=False)

    def match_pair(self, a: Any, b: Any, *, options: Any = None) -> Any:
        from sceneapi_io.data import FeatureSet, PairCorrespondences
        from sceneapi_io.errors import ContractViolation

        if not isinstance(a, FeatureSet) or not isinstance(b, FeatureSet):
            raise ContractViolation(
                "detector-based hloc match_pair expects two FeatureSet operands "
                "(traits.detector_free=False)"
            )
        self._require_root("matchers.superglue")
        indices, scores = self._run_match(a, b)
        return PairCorrespondences.from_indices(indices, scores=scores)

    def _run_match(self, a: Any, b: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """Write features -> run the sparse matcher -> read back matches0."""
        matcher_conf = SPARSE_MATCHER_CAPABILITY_CONFIGS.get(self._matcher, "superglue")
        with tempfile.TemporaryDirectory(prefix="sfmapi-hloc-io-") as workdir_name:
            workdir = Path(workdir_name)
            feature_path = workdir / "features.h5"
            matches_path = workdir / "matches.h5"
            pairs_path = workdir / "pairs.txt"
            _write_feature_h5(feature_path, {_PAIR_NAME_A: a, _PAIR_NAME_B: b})
            pairs_path.write_text(f"{_PAIR_NAME_A} {_PAIR_NAME_B}\n", encoding="utf-8")
            self._backend._run_runner_action(
                "hloc.matchFeatures",
                {
                    "pairs_path": str(pairs_path),
                    "feature_path": str(feature_path),
                    "matches_path": str(matches_path),
                    "matcher_conf": matcher_conf,
                    "overwrite": True,
                },
                workspace=workdir,
            )
            return _read_matches_h5(matches_path, _PAIR_NAME_A, _PAIR_NAME_B)


# ---- image staging ---------------------------------------------------------


def _stage_image(image: Any) -> tuple[str, Path, Any]:
    """``(name, image_dir, cleanup)`` for a sceneapi-io ImageRef.

    A ``MaterializedImage`` is referenced in place (no copy); an in-memory
    uint8 array is written to a temp directory as a single PNG.
    """
    from sceneapi_io.imagesource import MaterializedImage

    if isinstance(image, MaterializedImage):
        abs_path = Path(image.abs_path)
        return abs_path.name, abs_path.parent, (lambda: None)
    from PIL import Image

    workdir = Path(tempfile.mkdtemp(prefix="sfmapi-hloc-img-"))
    name = "image.png"
    Image.fromarray(np.asarray(image)).save(workdir / name)
    return name, workdir, (lambda: shutil.rmtree(workdir, ignore_errors=True))


# ---- FeatureSet shaping ----------------------------------------------------


def _build_feature_set(keypoints: Any, descriptors: Any, scores: Any) -> Any:
    """Shape raw hloc arrays into a contract-valid ``FeatureSet``.

    hloc stores descriptors as ``(D, N)``; they are transposed to
    ``(N, D)`` and dropped if they cannot be aligned to the keypoint count
    (rather than failing extraction). Scores likewise must match ``N``.
    """
    from sceneapi_io.data import FeatureSet

    kpts = np.ascontiguousarray(np.asarray(keypoints, dtype=np.float32).reshape(-1, 2))
    n = kpts.shape[0]
    desc = None
    if descriptors is not None:
        candidate = np.asarray(descriptors)
        if candidate.ndim == 2 and candidate.shape[0] != n and candidate.shape[1] == n:
            candidate = candidate.T
        if candidate.ndim == 2 and candidate.shape[0] == n:
            desc = np.ascontiguousarray(candidate)
    score = None
    if scores is not None:
        candidate_scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if candidate_scores.shape[0] == n:
            score = candidate_scores
    return FeatureSet(keypoints=kpts, descriptors=desc, scores=score)


# ---- HDF5 read/write (h5py imported lazily; engine-gated) ------------------


def _read_feature_h5(
    feature_path: Path, name: str
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    import h5py

    with h5py.File(str(feature_path), "r") as handle:
        group = handle[name]
        keypoints = np.asarray(group["keypoints"], dtype=np.float32)
        descriptors = np.asarray(group["descriptors"]) if "descriptors" in group else None
        scores = np.asarray(group["scores"], dtype=np.float32) if "scores" in group else None
    return keypoints, descriptors, scores


def _write_feature_h5(feature_path: Path, features: dict[str, Any]) -> None:
    import h5py

    with h5py.File(str(feature_path), "w") as handle:
        for name, feature_set in features.items():
            group = handle.create_group(name)
            group.create_dataset(
                "keypoints", data=np.asarray(feature_set.keypoints, dtype=np.float32)
            )
            if feature_set.descriptors is not None:
                # hloc's convention is (D, N)
                group.create_dataset(
                    "descriptors", data=np.ascontiguousarray(np.asarray(feature_set.descriptors).T)
                )
            if feature_set.scores is not None:
                group.create_dataset(
                    "scores", data=np.asarray(feature_set.scores, dtype=np.float32)
                )
            group.create_dataset("image_size", data=np.array([1, 1], dtype=np.int32))


def _find_pair_group(handle: Any, name0: str, name1: str) -> Any:
    """hloc match key conventions vary across versions; probe them all."""
    if name0 in handle and isinstance(handle[name0], type(handle)):
        # nested groups: f[name0][name1]
        try:
            if name1 in handle[name0]:
                return handle[name0][name1]
        except (TypeError, KeyError):
            pass
    candidates = [
        f"{name0}_{name1}",
        f"{name0}/{name1}",
        f"{name0.replace('/', '-')}_{name1.replace('/', '-')}",
    ]
    for key in candidates:
        if key in handle:
            return handle[key]
    raise KeyError(f"no match group for pair ({name0!r}, {name1!r}) in hloc matches file")


def _read_matches_h5(
    matches_path: Path, name0: str, name1: str
) -> tuple[np.ndarray, np.ndarray | None]:
    import h5py

    with h5py.File(str(matches_path), "r") as handle:
        group = _find_pair_group(handle, name0, name1)
        matches0 = np.asarray(group["matches0"]).reshape(-1)
        scores0 = (
            np.asarray(group["matching_scores0"], dtype=np.float32).reshape(-1)
            if "matching_scores0" in group
            else None
        )
    valid = matches0 >= 0
    idx0 = np.nonzero(valid)[0].astype(np.int64)
    idx1 = matches0[valid].astype(np.int64)
    indices = np.stack([idx0, idx1], axis=1) if idx0.size else np.empty((0, 2), dtype=np.int64)
    scores = None if scores0 is None else np.asarray(scores0[valid], dtype=np.float32)
    return indices, scores


__all__ = ["HlocFeatureExtractor", "HlocPairMatcher"]
