from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sceneapi.errors import CapabilityUnavailableError, NotFoundError, ValidationError
except ModuleNotFoundError:  # pragma: no cover

    class CapabilityUnavailableError(RuntimeError):  # type: ignore[no-redef]
        def __init__(self, *, capability: str, reason: str = "") -> None:
            super().__init__(reason or capability)

    class NotFoundError(RuntimeError):  # type: ignore[no-redef]
        pass

    class ValidationError(RuntimeError):  # type: ignore[no-redef]
        pass


from .colmap_db import (
    iter_correspondences as iter_database_correspondences,
)
from .colmap_db import (
    read_images,
    write_coordinate_matches,
)
from .colmap_db import (
    read_keypoints as read_database_keypoints,
)
from .engine import MatchEngine, PairMatchResult, VismatchEngine
from .models import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    UNAVAILABLE_MODELS,
    UNKNOWN_MODEL_REJECTIONS,
    USABLE_MODELS,
    assert_model_usable,
    model_catalog,
    model_info,
    normalize_model_id,
    portable_capabilities,
)
from .pairs import ImagePair, pairs_for_mode

PORTABLE_CAPABILITIES = portable_capabilities()


def _expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value).strip().strip('"'))).expanduser()


def _nested_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _unlink(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def _build_feature_set(keypoints: Any, descriptors: Any, scores: Any) -> Any:
    """Shape raw engine arrays into a contract-valid ``FeatureSet``.

    Keypoints are coerced to ``(N, 2)`` float32. Descriptors are kept at
    their native dtype but transposed if they arrive ``(D, N)``, and
    dropped (rather than failing extraction) if they cannot be aligned to
    ``N``; scores likewise must match ``N`` or are dropped.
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


def _mutual_nearest_neighbors(
    descriptors_a: np.ndarray, descriptors_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Mutual nearest-neighbor descriptor matches as ``(indices, scores)``.

    ``indices`` is an ``(M, 2)`` int64 array of index pairs into the two
    descriptor sets; ``scores`` is a monotone-in-closeness float32 array
    (``None`` when there are no matches). Uses the squared-L2 expansion so
    it stays memory-bounded for realistic keypoint counts.
    """
    a = np.asarray(descriptors_a, dtype=np.float64)
    b = np.asarray(descriptors_b, dtype=np.float64)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int64), None
    dists = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2.0 * (a @ b.T)
    nn_ab = dists.argmin(axis=1)
    nn_ba = dists.argmin(axis=0)
    idx_a = np.arange(a.shape[0])
    mutual = nn_ba[nn_ab] == idx_a
    matched_a = idx_a[mutual]
    matched_b = nn_ab[mutual]
    indices = np.stack([matched_a, matched_b], axis=1).astype(np.int64)
    closeness = np.sqrt(np.clip(dists[matched_a, matched_b], 0.0, None))
    scores = (1.0 / (1.0 + closeness)).astype(np.float32)
    return indices, scores


class VismatchBackend:
    name = "vismatch"
    version = "0.0.1"
    vendor = "gmberton/vismatch"
    PORTABLE_CAPABILITIES = PORTABLE_CAPABILITIES

    def __init__(self, *, engine: MatchEngine | None = None, model: str | None = None) -> None:
        self._engine = engine or VismatchEngine()
        active = normalize_model_id(model or DEFAULT_MODEL)
        if active not in AVAILABLE_MODELS:
            raise ValidationError(f"unknown Vismatch model {model!r}")
        self._model = active

    def capabilities(self) -> set[str]:
        if not self._engine.available():
            return set()
        return set(self.PORTABLE_CAPABILITIES)

    def runtime_versions(self) -> dict[str, str]:
        return {"backend": self.version, **self._engine.runtime_versions()}

    def list_backend_actions(self, *, include_schemas: bool = False) -> list[dict[str, Any]]:
        actions = [
            self._action_descriptor(
                "vismatch.list_models",
                "Vismatch model catalog",
                "utility",
                "List Vismatch-supported model ids, families, capabilities, and license hints.",
                side_effects="read",
                long_running=False,
                gpu_required=False,
                include_schemas=include_schemas,
            ),
            self._action_descriptor(
                "vismatch.inspect_model",
                "Inspect Vismatch model",
                "utility",
                "Return metadata and runtime availability for one Vismatch model.",
                side_effects="read",
                long_running=False,
                gpu_required=False,
                include_schemas=include_schemas,
            ),
            self._action_descriptor(
                "vismatch.extract_keypoints",
                "Vismatch keypoint extraction",
                "features",
                "Extract keypoints/descriptors to a JSON artifact through Vismatch's extractor API.",
                side_effects="write",
                long_running=True,
                gpu_required=True,
                include_schemas=include_schemas,
            ),
            self._action_descriptor(
                "vismatch.match_pairs",
                "Vismatch pair matching",
                "matching",
                "Run a selected Vismatch model over explicit image pairs and emit coordinate matches.",
                side_effects="write",
                long_running=True,
                gpu_required=True,
                include_schemas=include_schemas,
            ),
            self._action_descriptor(
                "vismatch.benchmark_model",
                "Benchmark Vismatch model",
                "benchmark",
                "Run a small pair-matching benchmark or return a dry-run model/runtime summary.",
                side_effects="read",
                long_running=True,
                gpu_required=True,
                include_schemas=include_schemas,
            ),
            self._action_descriptor(
                "vismatch.warm_models",
                "Warm Vismatch models",
                "utility",
                "Instantiate one or more Vismatch models and trigger weight download/cache population.",
                side_effects="write",
                long_running=True,
                gpu_required=True,
                include_schemas=include_schemas,
            ),
        ]
        return sorted(actions, key=lambda item: str(item["action_id"]))

    def get_backend_action(self, action_id: str) -> dict[str, Any]:
        for action in self.list_backend_actions(include_schemas=True):
            if action["action_id"] == action_id:
                return action
        raise NotFoundError(f"Backend action {action_id!r} not found")

    def validate_backend_action(self, action_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
        try:
            normalized = self._normalize_action_inputs(action_id, dict(inputs or {}))
        except Exception as exc:
            return {
                "action_id": action_id,
                "valid": False,
                "errors": [{"field": None, "message": str(exc)}],
                "normalized_inputs": {},
            }
        return {
            "action_id": action_id,
            "valid": True,
            "errors": [],
            "normalized_inputs": normalized,
        }

    def run_backend_action(
        self,
        action_id: str,
        inputs: dict[str, Any],
        *,
        workspace: Path | None = None,
        progress: Any | None = None,
    ) -> dict[str, Any]:
        normalized = self._normalize_action_inputs(action_id, dict(inputs or {}))
        if action_id == "vismatch.list_models":
            return {
                "models": model_catalog(),
                "default_model": DEFAULT_MODEL,
                "usable_models": list(USABLE_MODELS),
                "unavailable_models": dict(UNAVAILABLE_MODELS),
                "runtime": self.runtime_versions(),
            }
        if action_id == "vismatch.inspect_model":
            model = self._model_from_inputs(normalized)
            return {
                "model": model_info(model).as_dict(),
                "engine_available": self._engine.available(),
                "runtime": self.runtime_versions(),
            }
        if action_id == "vismatch.warm_models":
            self._require_engine("backend.actions")
            models = normalized.get("models") or [self._model_from_inputs(normalized)]
            warmed = [
                self._engine.warm_model(model=str(model), options=normalized) for model in models
            ]
            return {"models": warmed, "count": len(warmed)}
        if action_id == "vismatch.extract_keypoints":
            self._require_engine("features.extract")
            return self._run_extract_keypoints_action(normalized, workspace=workspace)
        if action_id == "vismatch.match_pairs":
            self._require_engine("matchers")
            return self._run_match_pairs_action(normalized, workspace=workspace, progress=progress)
        if action_id == "vismatch.benchmark_model":
            if normalized.get("dry_run", True):
                return {
                    "model": model_info(self._model_from_inputs(normalized)).as_dict(),
                    "engine_available": self._engine.available(),
                    "dry_run": True,
                }
            self._require_engine("matchers")
            start = time.perf_counter()
            result = self._run_match_pairs_action(
                normalized, workspace=workspace, progress=progress
            )
            result["elapsed_seconds"] = round(time.perf_counter() - start, 6)
            return result
        raise NotFoundError(f"Backend action {action_id!r} not found")

    def list_backend_config_schemas(self, *, include_schemas: bool = True) -> list[dict[str, Any]]:
        matcher_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "model": {"type": "string", "enum": list(USABLE_MODELS), "default": DEFAULT_MODEL},
                "device": {"type": "string", "default": "cpu"},
                "resize": {"type": ["integer", "array", "null"], "default": None},
                "max_num_keypoints": {"type": "integer", "minimum": 1, "default": 2048},
                "use_inliers": {"type": "boolean", "default": False},
                "overwrite_existing": {"type": "boolean", "default": True},
                "coordinate_precision": {"type": "integer", "minimum": 0, "default": 3},
                "image_root": {"type": "string"},
                "matcher_kwargs": {"type": "object"},
                "timeout_seconds": {"type": "number"},
            },
        }
        pair_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "pairs_path": {"type": "string"},
                "image_pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["image_name1", "image_name2"],
                        "properties": {
                            "image_name1": {"type": "string"},
                            "image_name2": {"type": "string"},
                        },
                    },
                },
                "overlap": {"type": "integer", "minimum": 1, "default": 1},
            },
        }
        return [
            self._config_descriptor(
                config_id="vismatch.pairs",
                stage="pairs",
                capability="pairs.explicit",
                option_schema=pair_schema,
                description="Vismatch pair selection options for explicit/exhaustive/sequential modes.",
                include_schema=include_schemas,
            ),
            self._config_descriptor(
                config_id="vismatch.matcher",
                stage="matcher",
                capability="matchers.lightglue",
                option_schema=matcher_schema,
                description="Vismatch matcher options. Use `model` to select any Vismatch model.",
                include_schema=include_schemas,
            ),
        ]

    def list_backend_artifact_contracts(self) -> list[dict[str, Any]]:
        return [
            {
                "contract_id": "vismatch.matches.coordinates",
                "stage": "matcher",
                "capability": "matchers.loftr",
                "provider": "vismatch",
                "display_name": "Vismatch coordinate matches",
                "description": "Raw coordinate correspondences emitted by Vismatch before COLMAP import.",
                "accepts": ["pairs.image_names.v1"],
                "emits": ["matches.coordinates.v1"],
                "preferred": "matches.coordinates.v1",
                "metadata": {"family": "vismatch", "format": "json"},
            },
            # One dataflow edge per row: the core artifact-contract
            # checker requires datatype-homogeneous accepts lists, so the
            # database import's two inputs (coordinates + pair list) are
            # two rows emitting the same match tables.
            {
                "contract_id": "vismatch.matches.database",
                "stage": "matcher",
                "capability": "matchers.lightglue",
                "provider": "vismatch",
                "display_name": "Vismatch COLMAP match database rows",
                "description": "COLMAP keypoints and matches tables populated from Vismatch coordinates.",
                "accepts": ["matches.coordinates.v1"],
                "emits": ["matches.indexed.v1"],
                "preferred": "matches.indexed.v1",
                "metadata": {"family": "colmap", "tables": ["keypoints", "matches"]},
            },
            {
                "contract_id": "vismatch.matches.database_pairs",
                "stage": "matcher",
                "capability": "matchers.lightglue",
                "provider": "vismatch",
                "display_name": "Vismatch match pair-list input",
                "description": "Pair list consumed by the COLMAP database import alongside coordinates.",
                "accepts": ["pairs.image_names.v1"],
                "emits": ["matches.indexed.v1"],
                "preferred": "matches.indexed.v1",
                "metadata": {"family": "colmap", "tables": ["keypoints", "matches"]},
            },
        ]

    def match(
        self,
        *,
        database_path: Path,
        mode: str,
        options: dict[str, Any],
        progress: Any | None = None,
    ) -> dict[str, Any]:
        self._require_engine(f"pairs.{mode}")
        options = self._merged_options(options)
        model = self._model_from_inputs(options)
        image_root = self._resolve_image_root(options, database_path=Path(database_path))
        images = read_images(Path(database_path))
        pairs = pairs_for_mode(mode, options, sorted(images))
        results = self._run_pairs(
            model=model,
            pairs=pairs,
            image_root=image_root,
            options=options,
            progress=progress,
        )
        summary = write_coordinate_matches(
            Path(database_path),
            results,
            overwrite_existing=bool(options.get("overwrite_existing", True)),
            coordinate_precision=int(options.get("coordinate_precision", 3)),
        )
        return {
            "database_path": str(database_path),
            "strategy": mode,
            "matcher": model,
            "engine": "vismatch",
            **summary.as_dict(),
        }

    def verify_matches(self, *, database_path: Path, options: dict[str, Any]) -> dict[str, Any]:
        raise CapabilityUnavailableError(
            capability="matches.verify",
            reason="Vismatch writes raw keypoints/matches only; run a COLMAP verifier next.",
        )

    # ---- sceneapi-io matching Protocols (native conformers) ---------------
    #
    # Vismatch implements the neutral FeatureExtractor / PairMatcher contracts
    # directly on this backend (no COLMAP database round-trip). Traits follow
    # the active catalog entry: detector-based (``sparse_local``, extractable)
    # models expose persistent keypoints and match FeatureSet operands into
    # ``indexed`` correspondences (mutual-NN over descriptors); detector-free
    # (``semi_dense`` / ``dense``, LoFTR/RoMa-class) models match image refs
    # into ``coordinate`` correspondences via the learned image matcher.

    def traits(self) -> Any:
        """Honest ``MatcherTraits`` for the active model's catalog family."""
        from sceneapi_io.matching import MatcherTraits

        detector_based = model_info(self._model).extractable
        return MatcherTraits(
            persistent_keypoints=detector_based,
            detector_free=not detector_based,
        )

    def extract(self, image: Any, *, options: Any = None) -> Any:
        """One image's persistent ``FeatureSet`` (detector-based models only)."""
        self._require_engine("features.extract")
        model = self._io_model(options)
        if not model_info(model).extractable:
            raise CapabilityUnavailableError(
                capability="features.extract",
                reason=(
                    f"Vismatch model {model!r} is detector-free; it has no "
                    "persistent keypoints to extract (use match_pair on image refs)"
                ),
            )
        name, path, tmp = self._io_image(image)
        try:
            keypoints, descriptors, scores = self._engine.extract_feature_arrays(
                model=model, image_name=name, path=path, options=self._io_options(options)
            )
        finally:
            _unlink(tmp)
        return _build_feature_set(keypoints, descriptors, scores)

    def match_pair(self, a: Any, b: Any, *, options: Any = None) -> Any:
        """Match one pair per the active model's operand contract."""
        model = self._io_model(options)
        if model_info(model).extractable:
            return self._match_features_indexed(a, b)
        return self._match_images_coordinates(a, b, model, options)

    def verify(self, pair: Any, *, options: Any = None) -> Any:
        """Vismatch has no standalone geometric verifier — honest decline.

        Mirrors :meth:`verify_matches`: Vismatch emits raw matches only, so
        geometric verification is a downstream COLMAP concern.
        """
        raise CapabilityUnavailableError(
            capability="matches.verify",
            reason="Vismatch has no standalone geometric verifier; run a COLMAP verifier next.",
        )

    def _io_model(self, options: Any) -> str:
        extra = self._io_options(options)
        raw = extra.get("model") or extra.get("vismatch_model")
        if raw is None:
            return self._model
        return self._model_from_inputs({"model": raw})

    @staticmethod
    def _io_options(options: Any) -> dict[str, Any]:
        extra = getattr(options, "extra", None)
        return dict(extra) if isinstance(extra, dict) else {}

    def _io_image(self, image: Any) -> tuple[str, Path, Path | None]:
        """``(name, path, tempfile_to_clean)`` for a sceneapi-io ImageRef.

        A ``MaterializedImage`` references an on-disk file; an in-memory
        uint8 array is written to a temp PNG so the path-based engine can
        read it (and cleaned up by the caller).
        """
        from sceneapi_io.imagesource import MaterializedImage

        if isinstance(image, MaterializedImage):
            return image.name, Path(image.abs_path), None
        from PIL import Image

        array = np.asarray(image)
        descriptor, tmp_name = tempfile.mkstemp(suffix=".png")
        os.close(descriptor)
        tmp = Path(tmp_name)
        Image.fromarray(array).save(tmp)
        return tmp.stem, tmp, tmp

    def _match_features_indexed(self, a: Any, b: Any) -> Any:
        from sceneapi_io.data import FeatureSet, PairCorrespondences
        from sceneapi_io.errors import ContractViolation

        if not isinstance(a, FeatureSet) or not isinstance(b, FeatureSet):
            raise ContractViolation(
                "detector-based Vismatch match_pair expects two FeatureSet operands "
                "(traits.detector_free=False)"
            )
        if a.descriptors is None or b.descriptors is None:
            raise ContractViolation(
                "detector-based Vismatch matching needs descriptors on both FeatureSets"
            )
        indices, scores = _mutual_nearest_neighbors(a.descriptors, b.descriptors)
        return PairCorrespondences.from_indices(indices, scores=scores)

    def _match_images_coordinates(self, a: Any, b: Any, model: str, options: Any) -> Any:
        from sceneapi_io.data import FeatureSet, PairCorrespondences
        from sceneapi_io.errors import ContractViolation

        if isinstance(a, FeatureSet) or isinstance(b, FeatureSet):
            raise ContractViolation(
                "detector-free Vismatch match_pair expects two image refs "
                "(traits.detector_free=True)"
            )
        self._require_engine(f"matchers.{model_info(model).capability.split('.')[-1]}")
        name_a, path_a, tmp_a = self._io_image(a)
        name_b, path_b, tmp_b = self._io_image(b)
        try:
            result = self._engine.match_pair(
                model=model,
                image_name1=name_a,
                image_name2=name_b,
                path1=path_a,
                path2=path_b,
                options=self._io_options(options),
            )
        finally:
            _unlink(tmp_a)
            _unlink(tmp_b)
        return PairCorrespondences.from_coordinates(
            np.asarray(result.matched_kpts1, dtype=np.float32),
            np.asarray(result.matched_kpts2, dtype=np.float32),
        )

    def read_keypoints(
        self,
        *,
        database_path: Path,
        image_id: int,
    ) -> tuple[list[list[float]], bytes, int]:
        return read_database_keypoints(Path(database_path), int(image_id))

    def iter_correspondences(self, *, database_path: Path):
        return iter_database_correspondences(Path(database_path))

    def _run_pairs(
        self,
        *,
        model: str,
        pairs: list[ImagePair],
        image_root: Path,
        options: dict[str, Any],
        progress: Any | None = None,
    ) -> list[PairMatchResult]:
        results: list[PairMatchResult] = []
        total = len(pairs)
        for index, pair in enumerate(pairs):
            self._progress(progress, "matching", index, total)
            path1 = image_root / pair.image_name1
            path2 = image_root / pair.image_name2
            if not path1.is_file():
                raise ValidationError(f"image not found: {path1}")
            if not path2.is_file():
                raise ValidationError(f"image not found: {path2}")
            results.append(
                self._engine.match_pair(
                    model=model,
                    image_name1=pair.image_name1,
                    image_name2=pair.image_name2,
                    path1=path1,
                    path2=path2,
                    options=options,
                )
            )
        self._progress(progress, "matching", total, total)
        return results

    def _run_match_pairs_action(
        self,
        inputs: dict[str, Any],
        *,
        workspace: Path | None,
        progress: Any | None,
    ) -> dict[str, Any]:
        model = self._model_from_inputs(inputs)
        image_root = self._resolve_image_root(inputs, database_path=None)
        pairs = pairs_for_mode("explicit", inputs, [])
        results = self._run_pairs(
            model=model,
            pairs=pairs,
            image_root=image_root,
            options=inputs,
            progress=progress,
        )
        payload = {
            "model": model,
            "num_pairs": len(results),
            "num_matches": sum(result.num_matches for result in results),
            "pairs": [
                {
                    "image_name1": result.image_name1,
                    "image_name2": result.image_name2,
                    "matched_kpts1": result.matched_kpts1.tolist(),
                    "matched_kpts2": result.matched_kpts2.tolist(),
                }
                for result in results
            ],
        }
        output_path = self._action_output_path(inputs, workspace, "vismatch_matches.json")
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {**payload, "output_path": str(output_path)}

    def _run_extract_keypoints_action(
        self,
        inputs: dict[str, Any],
        *,
        workspace: Path | None,
    ) -> dict[str, Any]:
        model = self._model_from_inputs(inputs)
        image_root = self._resolve_image_root(inputs, database_path=None)
        images = inputs.get("images") or []
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list) or not images:
            raise ValidationError("extract_keypoints requires images")
        outputs = [
            self._engine.extract_keypoints(
                model=model,
                image_name=str(image_name),
                path=image_root / str(image_name),
                options=inputs,
            )
            for image_name in images
        ]
        payload = {"model": model, "images": outputs, "num_images": len(outputs)}
        output_path = self._action_output_path(inputs, workspace, "vismatch_keypoints.json")
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {**payload, "output_path": str(output_path)}

    def _normalize_action_inputs(self, action_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
        self.get_backend_action(action_id)
        if "model" in inputs:
            self._model_from_inputs(inputs)
        if action_id in {"vismatch.match_pairs", "vismatch.benchmark_model"} and not bool(
            inputs.get("dry_run", action_id == "vismatch.benchmark_model")
        ):
            if not inputs.get("image_root"):
                raise ValidationError("image_root is required")
            pairs_for_mode("explicit", inputs, [])
        if action_id == "vismatch.extract_keypoints":
            if not inputs.get("image_root"):
                raise ValidationError("image_root is required")
            images = inputs.get("images")
            if not isinstance(images, (list, str)) or not images:
                raise ValidationError("images is required")
        if action_id == "vismatch.warm_models":
            models = inputs.get("models")
            if models is not None:
                if not isinstance(models, list):
                    raise ValidationError("models must be an array")
                for model in models:
                    self._model_from_inputs({"model": model})
        return inputs

    def _merged_options(self, options: dict[str, Any]) -> dict[str, Any]:
        merged = dict(options or {})
        backend_options = _nested_dict(merged.get("backend_options"))
        for section in ("pairs", "matcher"):
            merged.update(_nested_dict(backend_options.get(section)))
        pairs = _nested_dict(merged.get("pairs"))
        matcher = _nested_dict(merged.get("matcher"))
        merged.update(_nested_dict(pairs.get("backend_options")))
        merged.update(_nested_dict(matcher.get("backend_options")))
        return merged

    def _model_from_inputs(self, inputs: dict[str, Any]) -> str:
        matcher = _nested_dict(inputs.get("matcher"))
        model = (
            inputs.get("model")
            or inputs.get("vismatch_model")
            or _nested_dict(matcher.get("backend_options")).get("model")
            or matcher.get("model")
            or DEFAULT_MODEL
        )
        raw_model = str(model)
        model = normalize_model_id(raw_model)
        if model not in AVAILABLE_MODELS:
            if raw_model in UNKNOWN_MODEL_REJECTIONS:
                raise ValidationError(
                    f"unsupported Vismatch model {raw_model!r}: {UNKNOWN_MODEL_REJECTIONS[raw_model]}"
                )
            raise ValidationError(f"unknown Vismatch model {raw_model!r}")
        try:
            model = assert_model_usable(model)
        except ValueError as exc:
            raise ValidationError(
                f"Vismatch model {model!r} is not available for use: {exc}"
            ) from exc
        return model

    def _resolve_image_root(
        self,
        inputs: dict[str, Any],
        *,
        database_path: Path | None,
    ) -> Path:
        root = inputs.get("image_root")
        if root is None:
            portable = _nested_dict(inputs.get("portable"))
            root = _nested_dict(portable.get("matcher")).get("image_root")
        if root is None:
            root = os.environ.get("SFMAPI_VISMATCH_IMAGE_ROOT") or os.environ.get(
                "SFMAPI_IMAGE_ROOT"
            )
        if root is None and database_path is not None:
            root = database_path.parent / "images"
        if root is None:
            raise ValidationError("image_root is required")
        path = _expand_path(root).resolve()
        if not path.is_dir():
            raise ValidationError(f"image_root not found: {path}")
        return path

    def _action_output_path(
        self, inputs: dict[str, Any], workspace: Path | None, name: str
    ) -> Path:
        output = inputs.get("output_path")
        if output:
            path = _expand_path(str(output))
        else:
            root = Path(workspace) if workspace is not None else Path.cwd()
            path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _require_engine(self, capability: str) -> None:
        if not self._engine.available():
            raise CapabilityUnavailableError(
                capability=capability,
                reason=(
                    "Vismatch runtime is not available. Install sfmapi-vismatch[engine] "
                    "or run the container_service plugin image."
                ),
            )

    def _action_descriptor(
        self,
        action_id: str,
        display_name: str,
        category: str,
        description: str,
        *,
        side_effects: str,
        long_running: bool,
        gpu_required: bool,
        include_schemas: bool,
    ) -> dict[str, Any]:
        descriptor: dict[str, Any] = {
            "action_id": action_id,
            "backend": self.name,
            "display_name": display_name,
            "description": description,
            "category": category,
            "stability": "backend_extension",
            "side_effects": side_effects,
            "long_running": long_running,
            "supports_progress": long_running,
            "idempotent": side_effects == "read",
            "gpu_required": gpu_required,
            "required_capabilities": [],
            "metadata": {"family": "vismatch"},
        }
        if include_schemas:
            descriptor["input_schema"] = self._input_schema(action_id)
            descriptor["output_schema"] = {"type": "object"}
        return descriptor

    def _input_schema(self, action_id: str) -> dict[str, Any]:
        common = {
            "model": {"type": "string", "enum": list(USABLE_MODELS), "default": DEFAULT_MODEL},
            "device": {"type": "string", "default": "cpu"},
            "resize": {"type": ["integer", "array", "null"]},
            "max_num_keypoints": {"type": "integer", "minimum": 1, "default": 2048},
            "output_path": {"type": "string"},
        }
        if action_id in {"vismatch.list_models"}:
            return {"type": "object", "additionalProperties": False, "properties": {}}
        if action_id == "vismatch.inspect_model":
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {"model": common["model"]},
            }
        if action_id == "vismatch.warm_models":
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    **common,
                    "models": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(USABLE_MODELS)},
                    },
                },
            }
        if action_id == "vismatch.extract_keypoints":
            return {
                "type": "object",
                "additionalProperties": False,
                "required": ["image_root", "images"],
                "properties": {
                    **common,
                    "image_root": {"type": "string"},
                    "images": {"type": ["array", "string"], "items": {"type": "string"}},
                },
            }
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                **common,
                "image_root": {"type": "string"},
                "image_pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["image_name1", "image_name2"],
                        "properties": {
                            "image_name1": {"type": "string"},
                            "image_name2": {"type": "string"},
                        },
                    },
                },
                "pairs_path": {"type": "string"},
                "match_list_path": {"type": "string"},
                "use_inliers": {"type": "boolean", "default": False},
                "dry_run": {"type": "boolean", "default": action_id == "vismatch.benchmark_model"},
            },
        }

    def _config_descriptor(
        self,
        *,
        config_id: str,
        stage: str,
        capability: str,
        option_schema: dict[str, Any],
        description: str,
        include_schema: bool,
    ) -> dict[str, Any]:
        return {
            "config_id": config_id,
            "stage": stage,
            "capability": capability,
            "provider": self.name,
            "display_name": config_id,
            "description": description,
            "option_schema": option_schema if include_schema else None,
            "defaults": {},
            "metadata": {"family": "vismatch"},
        }

    def _progress(self, progress: Any | None, phase: str, current: int, total: int) -> None:
        if progress is None:
            return
        try:
            progress.phase_progress(phase, current=current, total=total)
        except Exception:
            return


__all__ = ["PORTABLE_CAPABILITIES", "VismatchBackend"]
