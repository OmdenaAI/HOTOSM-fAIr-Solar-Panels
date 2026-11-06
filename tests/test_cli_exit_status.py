"""`prepare` must signal failure: exit code plus a machine-readable status in report.json.

Regression tests for the bug where a fatal loader error (e.g. a corrupt Jiang ZIP) was caught,
written into report.json as an ERROR string, and the command still exited 0.
Synthetic data only; no dataset files or network are needed.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from solar_panels import cli

REPO = Path(__file__).resolve().parents[1]


def _item(name="img.bmp", with_object=True):
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    polys = [box(100, 100, 150, 150)] if with_object else []
    return "pv01", name, arr, polys, {"source": "pv01"}, None, None


def _gen(*items, then_raise=None):
    """Yield items, then optionally raise (a loader failing lazily, as real generators do)."""
    def g(*_a, **_k):
        yield from items
        if then_raise is not None:
            raise then_raise
    return g


def _run(tmp_path, monkeypatch, pv01=None, pv03=None, extra=()):
    """Run `prepare` through main() with patched Jiang loaders; return (exit_code, report)."""
    args = ["prepare", "--output", str(tmp_path / "out")]
    if pv01 is not None:
        monkeypatch.setattr(cli, "read_jiang_local", pv01 if pv03 is None else _by_subset(pv01, pv03))
        args += ["--jiang-pv01", "x"]
    if pv03 is not None:
        args += ["--jiang-pv03", "y"]
    code = cli.main(args + list(extra))
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    return code, report


def _by_subset(pv01, pv03):
    def read(source, limit, subset="PV01"):
        return (pv01 if subset == "PV01" else pv03)(source, limit, subset)
    return read


def test_clean_run_exits_zero_and_reports_ok(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a"), _item("b")))
    assert code == 0
    assert report["status"] == "ok"
    assert report["datasets"]["pv01"]["status"] == "ok"
    assert report["datasets"]["pv01"]["chips"] == 2
    assert "error" not in report["datasets"]["pv01"]


def test_error_before_any_image_is_failed_and_nonzero(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(then_raise=ValueError("bad archive schema")))
    assert code == 1
    assert report["status"] == "failed"
    ds = report["datasets"]["pv01"]
    assert ds["status"] == "failed"
    assert ds["images_loaded"] == 0 and ds["chips"] == 0
    assert ds["error"]["type"] == "ValueError"
    assert ds["error"]["message"] == "bad archive schema"
    assert "Traceback" in ds["error"]["traceback"]
    # the evidence is still written
    assert (tmp_path / "out" / "annotation_issues.md").exists()
    md = (tmp_path / "out" / "annotation_issues.md").read_text(encoding="utf-8")
    assert "Run status: FAILED" in md and "bad archive schema" in md


def test_error_after_partial_output_is_partial_and_nonzero(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a"), then_raise=OSError("truncated")))
    assert code == 2
    assert report["status"] == "partial"
    ds = report["datasets"]["pv01"]
    assert ds["status"] == "partial"
    assert ds["images_loaded"] == 1 and ds["chips"] == 1   # what was produced is kept
    assert ds["error"]["type"] == "OSError"


def test_allow_partial_makes_partial_exit_zero_but_keeps_status(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a"), then_raise=OSError("truncated")),
                        extra=["--allow-partial"])
    assert code == 0
    assert report["status"] == "partial"          # not disguised as success
    assert report["allow_partial"] is True
    assert report["datasets"]["pv01"]["status"] == "partial"
    md = (tmp_path / "out" / "annotation_issues.md").read_text(encoding="utf-8")
    assert "PARTIAL" in md and "--allow-partial" in md


def test_allow_partial_never_hides_a_run_that_produced_nothing(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(then_raise=ValueError("boom")),
                        extra=["--allow-partial"])
    assert code == 1
    assert report["status"] == "failed"


def test_empty_loader_without_exception_is_failed(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen())      # wrong path / layout: no pairs
    assert code == 1
    assert report["status"] == "failed"
    assert any("No matching image/label pairs" in i for i in report["datasets"]["pv01"]["issues"])


def test_one_dataset_failing_among_good_ones_is_partial(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a")),
                        pv03=_gen(then_raise=ValueError("pv03 broken")))
    assert code == 2
    assert report["status"] == "partial"
    assert report["datasets"]["pv01"]["status"] == "ok"
    assert report["datasets"]["pv03"]["status"] == "failed"
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a")),
                        pv03=_gen(then_raise=ValueError("pv03 broken")), extra=["--allow-partial"])
    assert code == 0 and report["status"] == "partial"


def test_every_dataset_failing_is_failed(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(then_raise=ValueError("a")),
                        pv03=_gen(then_raise=ValueError("b")))
    assert code == 1 and report["status"] == "failed"


def test_images_without_objects_warn_but_are_not_a_failure(tmp_path, monkeypatch):
    code, report = _run(tmp_path, monkeypatch, pv01=_gen(_item("a", with_object=False)))
    assert code == 0
    ds = report["datasets"]["pv01"]
    assert ds["status"] == "ok" and ds["chips"] == 0
    assert any("no chips were produced" in i for i in ds["issues"])


def test_exit_code_table():
    assert cli._exit_code("ok", False) == 0
    assert cli._exit_code("ok", True) == 0
    assert cli._exit_code("partial", False) == 2
    assert cli._exit_code("partial", True) == 0
    assert cli._exit_code("failed", False) == 1
    assert cli._exit_code("failed", True) == 1
    assert cli._run_status({}) == "failed"


def test_argument_errors_still_exit_through_systemexit(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--chip-size", "128", "--output", str(tmp_path / "o"), "--jiang-pv01", "x"])


def test_corrupt_zip_gives_nonzero_process_exit(tmp_path):
    """The ticket's own reproduction, through a real `python -m solar_panels` process."""
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"this is not a zip archive")
    out = tmp_path / "check"
    proc = subprocess.run(
        [sys.executable, "-m", "solar_panels", "prepare", "--jiang-pv01", str(broken), "--output", str(out)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["datasets"]["pv01"]["error"]["type"] == "BadZipFile"
    assert "FAILED" in proc.stderr


def _write_report(run_dir, **extra):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(
        json.dumps({"chip_size": 256, "datasets": {}, **extra}), encoding="utf-8")


def test_verify_outputs_rejects_failed_and_unaccepted_partial_runs(tmp_path):
    sys.path.insert(0, str(REPO))
    import verify_outputs

    _write_report(tmp_path / "failed", status="failed")
    with pytest.raises(SystemExit):
        verify_outputs.verify(tmp_path / "failed")

    _write_report(tmp_path / "partial", status="partial", allow_partial=False)
    with pytest.raises(SystemExit):
        verify_outputs.verify(tmp_path / "partial")

    _write_report(tmp_path / "accepted", status="partial", allow_partial=True)
    assert verify_outputs.verify(tmp_path / "accepted") == 0
    _write_report(tmp_path / "legacy")  # no status field: still verifiable
    assert verify_outputs.verify(tmp_path / "legacy") == 0
