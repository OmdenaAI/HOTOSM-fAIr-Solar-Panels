"""Plumbing tests for the zoom-degradation training sets and the trainer's entry checks (no dataset, no GPU, rfdetr
is never imported)."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_zoom_aug as bz  # noqa: E402


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def _tiny_coco(root: Path, n_pos: int = 3, n_neg: int = 3) -> None:
    """A COCO layout like convert_yolo_to_coco.py writes: train with positives and empties, valid and test copied."""
    for split in ("train", "valid", "test"):
        d = root / split
        d.mkdir(parents=True)
        images, anns = [], []
        for i in range(n_pos + n_neg):
            name = f"tile_{i}.png"
            Image.new("RGB", (256, 256), (i * 20, 100, 50)).save(d / name)
            images.append(dict(id=i, file_name=name, width=256, height=256))
            if i < n_pos:
                anns.append(dict(id=i, image_id=i, category_id=0, bbox=[10 + i, 20, 30, 40], area=1200, iscrowd=0, segmentation=[]))
        coco = dict(info=dict(description=f"tiny {split}"), licenses=[], categories=[dict(id=0, name="solar_panel")],
                    images=images, annotations=anns)
        (d / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(dict(tile_ground_m=18.9, splits={})), encoding="utf-8")


def test_degrade_returns_a_256_px_tile_for_every_zoom_step():
    img = Image.new("RGB", (256, 256), (10, 20, 30))
    for shift in (1, 2, 3):
        assert bz.degrade(img, shift).size == (256, 256)


def test_builder_adds_one_degraded_copy_per_positive_and_keeps_boxes_unchanged(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _tiny_coco(src)
    out = _run(ROOT / "scripts" / "build_zoom_aug.py", "--src", src, "--dst", dst, "--neg-every", "1", "--keep-native-neg-every", "1")
    assert out.returncode == 0, out.stderr
    coco = json.loads((dst / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    names = [im["file_name"] for im in coco["images"]]
    assert len(names) == 12 and len(coco["annotations"]) == 6  # 3 positives + 3 empties, each with one degraded copy
    assert sorted(n.rsplit("_", 1)[1] for n in names if "_z" in n) == ["z18.png"] * 2 + ["z19.png"] * 2 + ["z20.png"] * 2
    by_img = {im["id"]: im["file_name"] for im in coco["images"]}
    boxes = {}
    for an in coco["annotations"]:
        boxes.setdefault(by_img[an["image_id"]].split("_z")[0].replace(".png", ""), []).append(an["bbox"])
    assert all(len(b) == 2 and b[0] == b[1] for b in boxes.values())  # the copy carries the same box as its source
    for n in names:
        assert Image.open(dst / "train" / n).size == (256, 256)
    assert (dst / "valid" / "_annotations.coco.json").exists() and (dst / "manifest.json").exists()
    assert json.loads((dst / "valid" / "_annotations.coco.json").read_text())["images"].__len__() == 6  # untouched


def test_builder_keeps_one_native_empty_tile_in_n_for_the_fine_tune_set(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _tiny_coco(src, n_pos=2, n_neg=6)
    out = _run(ROOT / "scripts" / "build_zoom_aug.py", "--src", src, "--dst", dst, "--neg-every", "3", "--keep-native-neg-every", "3")
    assert out.returncode == 0, out.stderr
    coco = json.loads((dst / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    native = [im for im in coco["images"] if "_z" not in im["file_name"]]
    degraded = [im for im in coco["images"] if "_z" in im["file_name"]]
    assert len(native) == 2 + 2 and len(degraded) == 2 + 2  # every positive, one empty in three; copies of the same


def test_builder_and_trainer_stop_with_clear_messages_without_data(tmp_path):
    out = _run(ROOT / "scripts" / "build_zoom_aug.py", "--src", tmp_path / "none", "--dst", tmp_path / "dst")
    assert out.returncode != 0 and "manifest.json" in out.stderr
    (tmp_path / "dst").mkdir()
    out = _run(ROOT / "scripts" / "build_zoom_aug.py", "--src", tmp_path / "none", "--dst", tmp_path / "dst")
    assert out.returncode != 0 and "exists" in out.stderr
    out = _run(ROOT / "scripts" / "train_rfdetr.py", "--data-dir", tmp_path / "none", "--run", "x")
    assert out.returncode != 0 and "convert_yolo_to_coco.py" in out.stderr
    out = _run(ROOT / "scripts" / "train_rfdetr.py", "--help")
    assert out.returncode == 0 and "--online-degrade" in out.stdout and "--no-early-stop" in out.stdout
