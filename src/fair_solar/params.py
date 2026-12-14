"""Hyperparameter defaults, fixed training settings and parsing shared by the fAIr pack, `predict` and the tests.

The ten keys of `TRAINING_DEFAULTS` and `INFERENCE_DEFAULTS` are the ones a fAIr model item declares
(`mlm:hyperparameters`, at most ten); `FIXED_TRAINING` holds the rest of the fine-tune recipe, which the pack does
not expose. A library caller may still override a fixed setting by passing its key, which is how the tests train
on CPU. Training keys arrive with their `training.` prefix stripped by the platform; inference keys may arrive
with or without the `inference.` prefix, so the parsers accept both and ignore anything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TRAINING_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "encoder_lr_factor": 1.5,
    "val_ratio": 0.2,
    "block_size": 4,
    "early_stopping_patience": 0,
    "samples_per_epoch": 0,
}
INFERENCE_DEFAULTS: dict[str, Any] = {
    "confidence_threshold": 0.5,
    "max_detections": 300,
}
# The rest of the recipe of the published weights; not item parameters.
FIXED_TRAINING: dict[str, Any] = {
    "grad_accum_steps": 4,
    "weight_decay": 1e-4,
    "split_seed": 42,
    "use_ema": True,
    "flip_augmentation": True,
    "multi_scale": True,
}
NUM_QUERIES = 300  # RF-DETR-N object queries; `max_detections` cannot exceed it


@dataclass(frozen=True)
class SplitParams:
    val_ratio: float
    split_seed: int
    block_size: int


@dataclass(frozen=True)
class TrainParams:
    epochs: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    encoder_lr_factor: float
    weight_decay: float
    use_ema: bool
    early_stopping_patience: int
    samples_per_epoch: int
    flip_augmentation: bool
    multi_scale: bool


@dataclass(frozen=True)
class InferenceParams:
    confidence_threshold: float
    max_detections: int


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        return value.strip().lower() in {"true", "1", "yes", "on"}
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{key} must be a boolean, got {value!r}")


def _as_int(value: Any, key: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"{key} must be an integer, got {value!r}")
    result = int(number)
    if not minimum <= result <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}, got {result}")
    return result


def _as_float(value: Any, key: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{key} must be a number, got {value!r}")
    result = float(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}, got {result}")
    return result


def _value(params: dict[str, Any] | None, key: str, defaults: dict[str, Any]) -> Any:
    if not params:
        return defaults[key]
    for candidate in (key, f"training.{key}", f"inference.{key}"):
        if candidate in params and params[candidate] is not None:
            return params[candidate]
    return defaults[key]


_TRAINING = {**TRAINING_DEFAULTS, **FIXED_TRAINING}


def parse_split_params(hyperparameters: dict[str, Any] | None) -> SplitParams:
    get = lambda key: _value(hyperparameters, key, _TRAINING)  # noqa: E731
    return SplitParams(
        val_ratio=_as_float(get("val_ratio"), "val_ratio", 0.05, 0.5),
        split_seed=_as_int(get("split_seed"), "split_seed", 0, 2**31 - 1),
        block_size=_as_int(get("block_size"), "block_size", 1, 32),
    )


def parse_train_params(hyperparameters: dict[str, Any] | None) -> TrainParams:
    get = lambda key: _value(hyperparameters, key, _TRAINING)  # noqa: E731
    return TrainParams(
        epochs=_as_int(get("epochs"), "epochs", 1, 300),
        batch_size=_as_int(get("batch_size"), "batch_size", 1, 16),
        grad_accum_steps=_as_int(get("grad_accum_steps"), "grad_accum_steps", 1, 32),
        learning_rate=_as_float(get("learning_rate"), "learning_rate", 1e-7, 1e-2),
        encoder_lr_factor=_as_float(get("encoder_lr_factor"), "encoder_lr_factor", 0.01, 10.0),
        weight_decay=_as_float(get("weight_decay"), "weight_decay", 0.0, 1.0),
        use_ema=_as_bool(get("use_ema"), "use_ema"),
        early_stopping_patience=_as_int(get("early_stopping_patience"), "early_stopping_patience", 0, 100),
        samples_per_epoch=_as_int(get("samples_per_epoch"), "samples_per_epoch", 0, 100_000),
        flip_augmentation=_as_bool(get("flip_augmentation"), "flip_augmentation"),
        multi_scale=_as_bool(get("multi_scale"), "multi_scale"),
    )


def parse_inference_params(params: dict[str, Any] | None) -> InferenceParams:
    """Confidence threshold and detection cap from a request's `params`; unknown keys are ignored."""
    get = lambda key: _value(params, key, INFERENCE_DEFAULTS)  # noqa: E731
    return InferenceParams(
        confidence_threshold=_as_float(get("confidence_threshold"), "confidence_threshold", 0.0, 1.0),
        max_detections=_as_int(get("max_detections"), "max_detections", 1, NUM_QUERIES),
    )
