from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ModelFamily = Literal["sparse_local", "semi_dense", "dense"]
ModelAvailability = Literal["available", "unavailable"]

DEFAULT_MODEL = "xfeat"

# Copied from vismatch 1.2.1's public ``available_models`` list. This is the
# upstream catalog, not the plugin's selectable set.
AVAILABLE_MODELS: tuple[str, ...] = (
    "liftfeat",
    "loftr",
    "eloftr",
    "se2loftr",
    "xoftr",
    "aspanformer",
    "matchanything-eloftr",
    "matchanything-roma",
    "matchformer",
    "sift-lightglue",
    "superpoint-lightglue",
    "disk-lightglue",
    "aliked-lightglue",
    "doghardnet-lightglue",
    "roma",
    "romav2",
    "tiny-roma",
    "dedode",
    "steerers",
    "affine-steerers",
    "dedode-kornia",
    "sift-nn",
    "orb-nn",
    "patch2pix",
    "superglue",
    "r2d2",
    "d2net",
    "duster",
    "master",
    "doghardnet-nn",
    "xfeat",
    "xfeat-star",
    "xfeat-lightglue",
    "dedode-lightglue",
    "gim-dkm",
    "gim-lightglue",
    "omniglue",
    "xfeat-subpx",
    "xfeat-lightglue-subpx",
    "dedode-subpx",
    "superpoint-lightglue-subpx",
    "aliked-lightglue-subpx",
    "sift-sphereglue",
    "superpoint-sphereglue",
    "minima",
    "minima-roma",
    "minima-roma-tiny",
    "minima-superpoint-lightglue",
    "minima-loftr",
    "ufm",
    "rdd",
    "rdd-star",
    "rdd-lightglue",
    "rdd-aliked",
    "minima-xoftr",
    "edm",
    "lisrd-aliked",
    "lisrd-superpoint",
    "lisrd",
    "lisrd-sift",
    "ripe",
    "topicfm",
    "topicfm-plus",
    "silk",
    "zippypoint",
    "xfeat-steerers-perm",
    "xfeat-steerers-learned",
    "xfeat-star-steerers-perm",
    "xfeat-star-steerers-learned",
    "loma",
    "loma-r",
)

DENSE_MODELS = frozenset(
    {
        "roma",
        "romav2",
        "tiny-roma",
        "duster",
        "master",
        "matchanything-roma",
        "minima-roma",
        "minima-roma-tiny",
        "ufm",
    }
)

SEMI_DENSE_MODELS = frozenset(
    {
        "loftr",
        "eloftr",
        "se2loftr",
        "xoftr",
        "aspanformer",
        "matchanything-eloftr",
        "matchformer",
        "xfeat-star",
        "xfeat-star-steerers-perm",
        "xfeat-star-steerers-learned",
        "minima-loftr",
        "minima-xoftr",
        "edm",
        "rdd-star",
        "topicfm",
        "topicfm-plus",
    }
)

OPTIONAL_EXTRAS: dict[str, tuple[str, ...]] = {
    "omniglue": ("tensorflow",),
    "sift-sphereglue": ("torch_geometric",),
    "superpoint-sphereglue": ("torch_geometric",),
    "zippypoint": ("tensorflow",),
}

PLUGIN_MODEL_ALLOWLIST: tuple[str, ...] = (
    "romav2",
    "loma",
    "minima-roma",
    "sift-lightglue",
    "aliked-lightglue",
    "xfeat",
)

CUDA_ONLY_MODELS = frozenset(
    {
        # Upstream Vismatch asserts CUDA for these matcher constructors.
        "romav2",
        "minima-roma",
    }
)

MODEL_ALIASES: dict[str, str] = {
    "minimaroma": "minima-roma",
}

UNKNOWN_MODEL_REJECTIONS: dict[str, str] = {
    "aliked-superglue": (
        "Vismatch 1.2.1 does not provide an ALIKED+SuperGlue model. "
        "Use aliked-lightglue for ALIKED features in this plugin."
    ),
    "sift-superglue": (
        "Vismatch 1.2.1 does not provide a SIFT+SuperGlue model. "
        "Use sift-lightglue for SIFT features in this plugin."
    ),
}

RUNTIME_UNAVAILABLE_MODELS: dict[str, str] = {
    "omniglue": (
        "requires TensorFlow and OmniGlue runtime dependencies that are not installed "
        "by sfmapi-vismatch[engine]"
    ),
    "sift-sphereglue": (
        "requires torch_geometric, which is not installed by sfmapi-vismatch[engine]"
    ),
    "superpoint-sphereglue": (
        "requires torch_geometric, which is not installed by sfmapi-vismatch[engine]"
    ),
    "zippypoint": (
        "requires the TensorFlow ZippyPoint runtime on Python 3.11; "
        "sfmapi-vismatch targets Python 3.12"
    ),
}

UNAVAILABLE_MODELS: dict[str, str] = {
    model_id: "not enabled by the sfmapi-vismatch model allowlist"
    for model_id in AVAILABLE_MODELS
    if model_id not in PLUGIN_MODEL_ALLOWLIST
}
UNAVAILABLE_MODELS.update(RUNTIME_UNAVAILABLE_MODELS)

USABLE_MODELS: tuple[str, ...] = tuple(
    model_id for model_id in PLUGIN_MODEL_ALLOWLIST if model_id in AVAILABLE_MODELS
)


@dataclass(frozen=True)
class VismatchModel:
    model_id: str
    family: ModelFamily
    capability: str
    extractable: bool
    availability: ModelAvailability
    available_for_use: bool
    unavailable_reason: str | None = None
    license: str = "model-specific"
    commercial_use: str = "check_upstream_model_license"
    requires_extras: tuple[str, ...] = ()
    device_support: tuple[str, ...] = ("cpu", "cuda")
    default_options: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family": self.family,
            "capability": self.capability,
            "extractable": self.extractable,
            "availability": self.availability,
            "available_for_use": self.available_for_use,
            "unavailable_reason": self.unavailable_reason,
            "license": self.license,
            "commercial_use": self.commercial_use,
            "requires_extras": list(self.requires_extras),
            "device_support": list(self.device_support),
            "requires_cuda": self.device_support == ("cuda",),
            "default_options": dict(self.default_options),
        }


def model_family(model_id: str) -> ModelFamily:
    if model_id in DENSE_MODELS:
        return "dense"
    if model_id in SEMI_DENSE_MODELS:
        return "semi_dense"
    return "sparse_local"


def model_capability(model_id: str) -> str:
    if model_id == "master":
        return "matchers.mast3r"
    if "lightglue" in model_id or model_id in {"gim-lightglue", "rdd-lightglue"}:
        return "matchers.lightglue"
    if "superglue" in model_id or "sphereglue" in model_id:
        return "matchers.superglue"
    if model_id.endswith("-nn") or model_id in {"patch2pix", "gim-dkm"}:
        return "matchers.nn-mutual"
    if model_family(model_id) in {"dense", "semi_dense"}:
        return "matchers.loftr"
    return "matchers.nn-mutual"


def normalize_model_id(model_id: str) -> str:
    return MODEL_ALIASES.get(str(model_id), str(model_id))


def model_info(model_id: str) -> VismatchModel:
    model_id = normalize_model_id(model_id)
    if model_id not in AVAILABLE_MODELS:
        raise KeyError(model_id)
    family = model_family(model_id)
    unavailable_reason = UNAVAILABLE_MODELS.get(model_id)
    device_support = ("cuda",) if model_id in CUDA_ONLY_MODELS else ("cpu", "cuda")
    return VismatchModel(
        model_id=model_id,
        family=family,
        capability=model_capability(model_id),
        extractable=family == "sparse_local",
        availability="unavailable" if unavailable_reason else "available",
        available_for_use=unavailable_reason is None,
        unavailable_reason=unavailable_reason,
        requires_extras=OPTIONAL_EXTRAS.get(model_id, ()),
        device_support=device_support,
        default_options={
            "device": "cuda" if device_support == ("cuda",) else "cuda_if_available",
            "resize": None,
            "max_num_keypoints": 2048,
            "use_inliers": False,
        },
    )


def is_model_usable(model_id: str) -> bool:
    return normalize_model_id(model_id) in USABLE_MODELS


def assert_model_usable(model_id: str) -> str:
    model_id = normalize_model_id(model_id)
    if model_id not in AVAILABLE_MODELS:
        raise KeyError(model_id)
    reason = UNAVAILABLE_MODELS.get(model_id)
    if reason is not None:
        raise ValueError(reason)
    return model_id


def model_catalog() -> list[dict[str, Any]]:
    return [model_info(model_id).as_dict() for model_id in AVAILABLE_MODELS]


def portable_capabilities() -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                "pairs.exhaustive",
                "pairs.explicit",
                "pairs.sequential",
                *(model_capability(model_id) for model_id in USABLE_MODELS),
            }
        )
    )


__all__ = [
    "AVAILABLE_MODELS",
    "CUDA_ONLY_MODELS",
    "DEFAULT_MODEL",
    "DENSE_MODELS",
    "MODEL_ALIASES",
    "PLUGIN_MODEL_ALLOWLIST",
    "RUNTIME_UNAVAILABLE_MODELS",
    "SEMI_DENSE_MODELS",
    "UNAVAILABLE_MODELS",
    "UNKNOWN_MODEL_REJECTIONS",
    "USABLE_MODELS",
    "ModelAvailability",
    "ModelFamily",
    "VismatchModel",
    "assert_model_usable",
    "is_model_usable",
    "model_capability",
    "model_catalog",
    "model_family",
    "model_info",
    "normalize_model_id",
    "portable_capabilities",
]
