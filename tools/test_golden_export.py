"""Golden vectors must describe a finite network, and stay as they were otherwise."""

import json
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "public/models/aethersr-c16d2.json"
GOLDEN = ROOT / "public/models/golden-c16d2.json"


def export(monkeypatch, model, out):
    monkeypatch.setattr(sys, "argv", ["export-golden.py", "--model", str(model), "--out", str(out)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(ROOT / "tools/export-golden.py"), run_name="__main__")
    return exit_info.value.code


def test_production_vectors_are_reproduced(monkeypatch, tmp_path):
    out = tmp_path / "golden.json"
    assert export(monkeypatch, MODEL, out) == 0
    actual, expected = json.loads(out.read_text()), json.loads(GOLDEN.read_text())
    assert actual["input"] == expected["input"]
    assert actual["output"] == pytest.approx(expected["output"], abs=1e-5)


def test_non_finite_model_is_rejected_and_keeps_existing_vectors(monkeypatch, tmp_path):
    document = json.loads(MODEL.read_text())
    document["weights"]["body.0.bias"][0] = float("nan")
    model = tmp_path / "model.json"
    model.write_text(json.dumps(document))
    out = tmp_path / "golden.json"
    out.write_text("previous")
    assert export(monkeypatch, model, out) not in (0, None)
    assert out.read_text() == "previous"
