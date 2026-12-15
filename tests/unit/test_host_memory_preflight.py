"""DS41 target naming coverage for both model generations."""

import pytest

from scripts.server.host_memory_preflight import is_ds41_model_name


@pytest.mark.parametrize(
    "model",
    [
        "/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf",
        "/models/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf",
        "1017-MXFP4.gguf",
        "1214-AD-MXFP4.gguf",
        "/models/ds41-1017/model.gguf",
        "/models/ds41-1214/model.gguf",
    ],
)
def test_ds41_target_names(model: str) -> None:
    assert is_ds41_model_name(model)


def test_ds41_drafter_is_excluded() -> None:
    assert not is_ds41_model_name("/models/ds41-1214/DeepSeek-V4.1-Flash-1214-DSpark.gguf")
