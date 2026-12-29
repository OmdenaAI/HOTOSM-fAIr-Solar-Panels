"""Training side: labels -> pixel boxes, a CPU fine-tune of a random-initialised RF-DETR Nano, ONNX export parity."""

import io
from pathlib import Path

import numpy as np
import pytest

from fair_solar import inference, tiles
from fair_solar.params import parse_train_params

from .conftest import EMPTY_X, PANELS_PX

pytest.importorskip("rfdetr", reason="the train extra is not installed")

from fair_solar import training  # noqa: E402

CPU_OVERRIDES = {"epochs": 1, "batch_size": 2, "grad_accum_steps": 1, "multi_scale": False}


@pytest.fixture(scope="module")
def random_checkpoint() -> bytes:
    return training.random_init_checkpoint_bytes(seed=0)


def test_labels_for_chips(toy_chips: Path, toy_labels: Path) -> None:
    names = [p.name for p in tiles.chip_paths(toy_chips)]
    boxes = training.labels_for_chips(toy_chips, toy_labels, names)
    assert set(boxes) == set(names)
    for name in names:
        x, _, _ = tiles.parse_tile(name)
        expected = [] if x == EMPTY_X else sorted(PANELS_PX)
        got = sorted(tuple(round(v) for v in box) for box in boxes[name])
        assert got == expected, name


def test_train_kwargs_cpu_safe() -> None:
    params = parse_train_params(CPU_OVERRIDES)
    kwargs = training.train_kwargs(params, 0, "cpu", Path("d"), Path("o"))
    assert kwargs["multi_scale"] == "off" and kwargs["amp_dtype"] is None and kwargs["num_workers"] == 0
    assert kwargs["lr_encoder"] == pytest.approx(params.learning_rate * params.encoder_lr_factor)
    assert kwargs["compute_val_loss"] is True
    assert training.train_kwargs(parse_train_params({}), 0, "cuda", Path("d"), Path("o"))["multi_scale"] == "per-batch"


def test_fine_tune_and_export(toy_chips: Path, toy_labels: Path, random_checkpoint: bytes, tmp_path: Path) -> None:
    import onnx
    import onnxruntime as ort
    import torch

    names = [p.name for p in tiles.chip_paths(toy_chips)]
    train_names, val_names = tiles.spatial_split(names, 0.2, 42, 4)
    boxes = training.labels_for_chips(toy_chips, toy_labels, names)
    dataset = training.write_coco_dataset(toy_chips, boxes, train_names, val_names, tmp_path / "dataset")
    assert (dataset / "train" / "_annotations.coco.json").exists() and (dataset / "valid").is_dir()

    start = training.write_checkpoint(random_checkpoint, tmp_path)
    best = training.train_rfdetr(start, dataset, tmp_path / "run", parse_train_params(CPU_OVERRIDES), 0, "cpu")
    train_losses, val_losses = training.loss_history(tmp_path / "run" / "metrics.csv")
    assert len(train_losses) == len(val_losses) == 1
    assert train_losses[0] > 0 and val_losses[0] > 0
    trained_bytes = training.checkpoint_bytes(best)
    trained = torch.load(io.BytesIO(trained_bytes), map_location="cpu", weights_only=True)
    base = torch.load(io.BytesIO(random_checkpoint), map_location="cpu", weights_only=True)
    assert trained["model_name"] == "RFDETRNano" and trained["model_config"]["num_classes"] == 1
    assert trained["args"]["class_names"] == [training.CLASS_NAME]
    assert trained["args"]["dataset_dir"] is None and trained["args"]["output_dir"] is None
    assert trained["model"].keys() == base["model"].keys()
    assert any(not torch.equal(trained["model"][k], base["model"][k]) for k in trained["model"])

    onnx_bytes = training.export_onnx_bytes(random_checkpoint, tmp_path / "export")
    proto = onnx.load_from_string(onnx_bytes)
    onnx.checker.check_model(proto)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    (node,) = session.get_inputs()
    assert node.shape == [1, 3, 384, 384]
    assert {o.name for o in session.get_outputs()} == {inference.DETS_OUTPUT, inference.LOGITS_OUTPUT}
    rng = np.random.default_rng(0)
    batch = inference.preprocess_array(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    dets, logits = inference.run_session(session, batch)
    assert dets.shape == (1, 300, 4) and logits.shape == (1, 300, 2)
    module = training.build_detector(training.write_checkpoint(random_checkpoint, tmp_path / "m"), "cpu").model.model
    with torch.no_grad():
        out = module.eval()(torch.from_numpy(batch))
    np.testing.assert_allclose(dets, out["pred_boxes"].numpy(), atol=1e-3)
    np.testing.assert_allclose(logits, out["pred_logits"].numpy(), atol=1e-3)
