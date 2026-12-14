import pytest

from fair_solar import params


def test_declared_keys_are_ten() -> None:
    assert len(params.TRAINING_DEFAULTS) + len(params.INFERENCE_DEFAULTS) == 10
    assert not set(params.FIXED_TRAINING) & set(params.TRAINING_DEFAULTS)


def test_parse_params_accepts_prefixes_and_ignores_unknown_keys() -> None:
    cfg = params.parse_inference_params({"inference.confidence_threshold": "0.25", "nms_threshold": 0.9, "foo": 1})
    assert cfg == params.InferenceParams(confidence_threshold=0.25, max_detections=300)
    assert params.parse_inference_params(None) == params.InferenceParams(0.5, 300)
    train = params.parse_train_params({"training.epochs": "3", "use_ema": "false", "multi_scale": 0})
    assert (train.epochs, train.use_ema, train.multi_scale) == (3, False, False)
    assert params.parse_train_params({}).grad_accum_steps == params.FIXED_TRAINING["grad_accum_steps"]
    assert params.parse_split_params(None).split_seed == params.FIXED_TRAINING["split_seed"]
    with pytest.raises(ValueError, match="confidence_threshold"):
        params.parse_inference_params({"confidence_threshold": 1.5})
    with pytest.raises(ValueError, match="max_detections"):
        params.parse_inference_params({"max_detections": 0})
    with pytest.raises(ValueError, match="epochs"):
        params.parse_train_params({"epochs": 2.5})
    with pytest.raises(ValueError, match="use_ema"):
        params.parse_train_params({"use_ema": "maybe"})
