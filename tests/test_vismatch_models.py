from __future__ import annotations

import pytest

from sceneapi_match.vismatch.models import (
    AVAILABLE_MODELS,
    CUDA_ONLY_MODELS,
    DEFAULT_MODEL,
    MODEL_ALIASES,
    UNAVAILABLE_MODELS,
    USABLE_MODELS,
    assert_model_usable,
    model_info,
    portable_capabilities,
)


def test_model_catalog_covers_current_vismatch_models() -> None:
    assert "superpoint-lightglue" in AVAILABLE_MODELS
    assert "aliked-lightglue" in AVAILABLE_MODELS
    assert "master" in AVAILABLE_MODELS
    assert "loma-r" in AVAILABLE_MODELS
    assert len(AVAILABLE_MODELS) >= 60


def test_model_metadata_maps_to_canonical_capabilities() -> None:
    assert model_info("sift-lightglue").capability == "matchers.lightglue"
    assert model_info("aliked-lightglue").capability == "matchers.lightglue"
    assert model_info("romav2").capability == "matchers.loftr"
    assert model_info("loma").capability == "matchers.nn-mutual"
    assert "pairs.explicit" in portable_capabilities()


def test_model_metadata_exposes_runtime_device_constraints() -> None:
    assert {"romav2", "minima-roma"} == CUDA_ONLY_MODELS
    assert model_info("romav2").device_support == ("cuda",)
    assert model_info("romav2").default_options["device"] == "cuda"
    assert model_info("minimaroma").as_dict()["requires_cuda"] is True
    assert model_info("loma").device_support == ("cpu", "cuda")
    assert model_info("xfeat").as_dict()["requires_cuda"] is False


def test_plugin_defines_usable_model_set() -> None:
    assert set(USABLE_MODELS).issubset(AVAILABLE_MODELS)
    assert DEFAULT_MODEL == "xfeat"
    assert set(USABLE_MODELS) == {
        "romav2",
        "loma",
        "minima-roma",
        "sift-lightglue",
        "aliked-lightglue",
        "xfeat",
    }
    assert MODEL_ALIASES == {"minimaroma": "minima-roma"}
    assert "superpoint-lightglue" not in USABLE_MODELS
    assert "loftr" not in USABLE_MODELS
    assert "sift-nn" not in USABLE_MODELS
    assert "omniglue" not in USABLE_MODELS
    assert "sift-sphereglue" not in USABLE_MODELS
    assert "superpoint-sphereglue" not in USABLE_MODELS
    assert "zippypoint" not in USABLE_MODELS
    assert "not enabled" in UNAVAILABLE_MODELS["superpoint-lightglue"]


def test_unusable_models_have_actionable_reasons() -> None:
    info = model_info("zippypoint")
    assert info.available_for_use is False
    assert info.availability == "unavailable"
    assert "Python 3.11" in str(info.unavailable_reason)

    with pytest.raises(ValueError, match="TensorFlow"):
        assert_model_usable("omniglue")


def test_minimaroma_alias_resolves_to_minima_roma() -> None:
    assert assert_model_usable("minimaroma") == "minima-roma"
    assert model_info("minimaroma").model_id == "minima-roma"
