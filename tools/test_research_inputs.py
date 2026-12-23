"""Research tools must not misread, misalign or invent values from incomplete input."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import video_degrade_lib

TOOLS = Path(__file__).resolve().parent


@pytest.mark.parametrize("tool", ["analyze.py", "instrument_analysis.py"])
def test_envelopes_are_read_as_utf8_under_any_locale(tool):
    # The tools accept only envelopes below the repository's ignored R cache.
    cache = TOOLS.parent / ".cache" / "m1010r"
    created = [path for path in (cache, cache.parent) if not path.exists()]
    cache.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=cache))
    try:
        envelope = directory / "envelope.json"
        # U+00C1 is C3 81 in UTF-8; 81 is undefined in cp1252 and in ASCII.
        envelope.write_bytes(json.dumps({"result": {"errors": ["\u00c1udio"]}}, ensure_ascii=False).encode("utf-8"))
        environment = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0",
                       "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run([sys.executable, str(TOOLS / "m1010r" / tool), str(envelope)],
                                capture_output=True, text=True, env=environment)
    finally:
        shutil.rmtree(directory)
        for path in created:
            path.rmdir()
    assert result.returncode == 0, result.stderr
    assert "codec" not in result.stdout
    if tool == "analyze.py":
        assert json.loads(result.stdout)["errors"] == ["\u00c1udio"]


def test_single_seed_deviation_is_not_measured():
    spec = importlib.util.spec_from_file_location("m7_screen_report", TOOLS / "m7-screen-report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cell = {"clip": "clip", "category": "film", "crf": 26}
    models = {f"R0-seed{seed}": {"perCell": [{**cell, "psnr": 30.0 + seed}]} for seed in (1, 2)}
    models["production"] = {"perCell": [{**cell, "psnr": 30.0}]}
    assert module.summarize_arms(models, {"R0": ["R0-seed1"]}, "production")["R0"]["sd"] is None
    both = module.summarize_arms(models, {"R0": ["R0-seed1", "R0-seed2"]}, "production")["R0"]
    assert both["sd"] == pytest.approx(0.5 ** 0.5)


def test_patch_harvest_rejects_a_missing_lr_frame(tmp_path):
    for name, size, count in (("hr", 16, 3), ("lr", 8, 2)):
        (tmp_path / name).mkdir()
        for index in range(count):
            Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(tmp_path / name / f"{index}.png")
    sink = {"lr": [], "hr": []}
    arguments = (str(tmp_path / "hr"), str(tmp_path / "lr"), sink, 8, 1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="3 HR frames but 2 LR frames"):
        video_degrade_lib.harvest_patches(*arguments)
    assert sink == {"lr": [], "hr": []}
    (tmp_path / "hr" / "2.png").unlink()
    assert video_degrade_lib.harvest_patches(*arguments) == 2
