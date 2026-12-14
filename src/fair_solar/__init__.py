"""fair_solar: RF-DETR Nano (384 px) rooftop solar panel detection for HOT fAIr.

The serving path (this module, params, tiles, inference, evaluation) needs numpy and rasterio only and never
imports torch. Fine-tuning, checkpoint handling and the ONNX export live in fair_solar.training and need the
`train` extra (rfdetr, torch).
"""

__version__ = "0.1.0"

from fair_solar.inference import postprocess, predict_directory, preprocess
from fair_solar.params import (
    FIXED_TRAINING,
    INFERENCE_DEFAULTS,
    NUM_QUERIES,
    TRAINING_DEFAULTS,
    InferenceParams,
    SplitParams,
    TrainParams,
    parse_inference_params,
    parse_split_params,
    parse_train_params,
)
from fair_solar.tiles import chip_paths, parse_tile, spatial_split

__all__ = [
    "FIXED_TRAINING",
    "INFERENCE_DEFAULTS",
    "NUM_QUERIES",
    "TRAINING_DEFAULTS",
    "InferenceParams",
    "SplitParams",
    "TrainParams",
    "__version__",
    "chip_paths",
    "parse_inference_params",
    "parse_split_params",
    "parse_tile",
    "parse_train_params",
    "postprocess",
    "predict_directory",
    "preprocess",
    "spatial_split",
]
