"""Exact matches and empty inputs must not corrupt a reported score."""
import importlib.util
import json
import math
from pathlib import Path
import sys

from PIL import Image
import pytest
import torch
import torch.nn.functional as F

TOOLS = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


captured_eval = load("captured-eval")
videobench_neural = load("videobench-neural")
cross_degradation = load("cross-degradation")


class Doubler:
    """Stands in for the network: the scoring is under test, not the model."""

    def to(self, device):
        return self

    def __call__(self, lr):
        return F.interpolate(lr, scale_factor=2, mode="nearest")


def noise(path, size, seed):
    pixels = torch.randint(0, 256, (size * size * 3,), generator=torch.Generator().manual_seed(seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes("RGB", (size, size), bytes(pixels.tolist())).save(path)


def black(path, size, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size)).save(path)


def captured_root(root, frames):
    clip = root / "clips" / "clip"
    for index, draw in enumerate(frames):
        draw(clip / "master" / f"{index:04d}.png", 32, index)
        draw(clip / "decoded" / "h264_high" / f"{index:04d}.png", 16, 100 + index)
    (root / "prepared.json").write_text(json.dumps({"clips": [{"id": "clip", "category": "nature"}]}))


def video_root(root, frames):
    listed = []
    for index, draw in enumerate(frames):
        draw(root / "natural" / "master" / f"{index}.png", 32, index)
        draw(root / "natural" / "decoded" / "h264-high" / f"frame_{index:04d}.png", 16, 100 + index)
        listed.append({"index": index, "master_file": f"natural/master/{index}.png"})
    (root / "manifest.json").write_text(json.dumps({"categories": {"natural": {"frames": listed}}}))


def report_of(tool, root, monkeypatch):
    monkeypatch.setattr(tool, "load_model", lambda path: (Doubler(), {}))
    out = root / "report.json"
    monkeypatch.setattr(sys, "argv", ["tool", "--model", "stub.json", "--root", str(root), "--out", str(out)])
    assert tool.main() == 0
    return json.loads(out.read_text())


def test_captured_eval_leaves_an_exact_frame_out_of_every_method(tmp_path, monkeypatch):
    captured_root(tmp_path, [black, noise, noise])
    report = report_of(captured_eval, tmp_path, monkeypatch)
    cell = report["perClip"][0]["conditions"]["h264_high"]
    assert cell["framesExcludedInfinitePsnr"] == 1
    methods = ("neural", "catmull_rom", "bilinear", "lanczos", "nearest")
    assert {cell[m][metric]["n"] for m in methods for metric in ("psnr", "ssim")} == {2}
    assert cell["clipMeanDiffVsCatmull"]["psnr"] == pytest.approx(
        cell["neural"]["psnr"]["mean"] - cell["catmull_rom"]["psnr"]["mean"])
    assert math.isfinite(report["aggregate"]["h264_high"]["psnr"]["meanDiff"])
    # Indexes still name the frame on disk, although frame 0 was not scored.
    assert {cell["worstFrame"], cell["bestFrame"]} == {1, 2}


def test_videobench_neural_leaves_an_exact_frame_out_of_both_methods(tmp_path, monkeypatch):
    video_root(tmp_path, [black, noise, noise])
    cell = report_of(videobench_neural, tmp_path, monkeypatch)["results"]["natural"]["h264-high"]
    assert cell["frames"] == 2
    assert cell["framesExcludedInfinitePsnr"] == 1
    assert cell["neural"]["ssim"]["n"] == cell["catmull_rom"]["ssim"]["n"] == 2
    assert cell["deltaPsnrDbMean"] == pytest.approx(
        cell["neural"]["psnr"]["mean"] - cell["catmull_rom"]["psnr"]["mean"])


@pytest.mark.parametrize("frames", [[], [black]])
@pytest.mark.parametrize("tool, make_root", [(captured_eval, captured_root), (videobench_neural, video_root)])
def test_scoring_nothing_is_an_error(tmp_path, monkeypatch, tool, make_root, frames):
    make_root(tmp_path, frames)
    (tmp_path / "clips" / "clip" / "master").mkdir(parents=True, exist_ok=True)
    with pytest.raises(SystemExit, match="no frame scored"):
        report_of(tool, tmp_path, monkeypatch)


def test_videobench_p5_is_not_the_minimum():
    assert videobench_neural.distribution([float(v) for v in range(21)])["p5"] == 1.0


def test_cross_degradation_reports_the_images_scored(tmp_path, monkeypatch):
    (tmp_path / "seed1.json").write_text("{}")
    summary = {m: {"psnr": {"mean": 30.0}} for m in ("neural", "catmull_rom")}
    monkeypatch.setattr(cross_degradation, "score", lambda *args: {
        "images": 12, "summary": summary, "neuralOverCatmullRom": {"psnrDb": 0.0}})
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["tool", "--rows", f"box={tmp_path / 'seed*.json'}", "--columns", "box",
                                      "--limit", "30", "--out", str(out)])
    assert cross_degradation.main() == 0
    assert json.loads(out.read_text())["images"] == 12
