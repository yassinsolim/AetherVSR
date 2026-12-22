"""Captured-footage and seed reports must not record values nobody measured."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

TOOLS = Path(__file__).resolve().parent


def load_tool(filename: str, monkeypatch):
    # The scripts import their siblings by bare name, as they do from the CLI.
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location(
        filename.removesuffix(".py").replace("-", "_") + "_under_test", TOOLS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strict_json(path: Path) -> dict:
    """Parses as JSON.parse does: NaN and Infinity are not JSON."""
    def reject(token: str):
        raise ValueError(f"{path.name} contains {token}, which is not JSON")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def write_clip(root: Path, cid: str, frames: list[np.ndarray], condition: str = "h264_typical") -> None:
    """Writes master frames and their exact 2x box downsample as the decode."""
    master = root / "clips" / cid / "master"
    decoded = root / "clips" / cid / "decoded" / condition
    master.mkdir(parents=True)
    decoded.mkdir(parents=True)
    for index, hr in enumerate(frames):
        lr = hr.reshape(hr.shape[0] // 2, 2, hr.shape[1] // 2, 2, 3).mean((1, 3)).round().astype(np.uint8)
        Image.fromarray(hr).save(master / f"{index:04d}.png")
        Image.fromarray(lr).save(decoded / f"{index:04d}.png")


def noise(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)


class Nearest(torch.nn.Module):
    """A stand-in network that is measurably sharper than Catmull-Rom."""

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        return lr.repeat_interleave(2, 2).repeat_interleave(2, 3)


MOVING = [noise(1), noise(2)]
STATIC = [noise(3), noise(3)]
FLAT = [np.full((64, 64, 3), 0, dtype=np.uint8)] * 2


@pytest.fixture
def temporal(monkeypatch, tmp_path):
    """Runs captured-temporal on synthetic clips, with OpenCV replaced by zero motion."""
    def box(img, *_args, sigmaX, **_kwargs):
        weight = sigmaX / 4
        return (1 - 2 * weight) * img + weight * (np.roll(img, 1, 0) + np.roll(img, -1, 0))

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        INTER_LINEAR=1, BORDER_REPLICATE=1, GaussianBlur=box,
        calcOpticalFlowFarneback=lambda prev, *_args: np.zeros((*prev.shape, 2), np.float32),
        remap=lambda img, *_args, **_kwargs: img,
    ))
    tool = load_tool("captured-temporal.py", monkeypatch)
    out = tmp_path / "report.json"

    def run(clips: dict[str, list[np.ndarray]], model: torch.nn.Module, condition: str = "h264_typical"):
        for cid, frames in clips.items():
            write_clip(tmp_path, cid, frames)
        (tmp_path / "prepared.json").write_text(json.dumps({"clips": [{"id": cid} for cid in clips]}))
        monkeypatch.setattr(tool, "load_model", lambda _path: (model, {}))
        monkeypatch.setattr(sys, "argv", ["captured-temporal.py", "--model", "stub.json",
                                          "--root", str(tmp_path), "--condition", condition, "--out", str(out)])
        assert tool.main() == 0
        return strict_json(out)

    return SimpleNamespace(run=run, tool=tool, out=out)


@pytest.mark.parametrize("still", [STATIC, FLAT], ids=["static", "flat"])
def test_a_clip_without_motion_does_not_lose_or_skew_the_run(temporal, still):
    report = temporal.run({"moving": MOVING, "still": still}, Nearest())

    entry, aggregate = report["perClip"]["still"], report["aggregate"]
    assert entry["neural"]["mcResidual"] == 0
    for key in ("neuralOverCatmullResidual", "neuralOverReferenceResidual",
                "catmullOverReferenceResidual", "blurControl0p5OverReference"):
        assert entry[key] is None
        assert report["perClip"]["moving"][key] > 0
    moving = report["perClip"]["moving"]
    assert aggregate["neuralOverCatmullResidual"]["mean"] == moving["neuralOverCatmullResidual"]
    assert aggregate["neuralOverCatmullResidual"]["clips"] == 1
    assert aggregate["neuralOverCatmullResidual"]["clipsWithoutRatio"] == 1
    assert aggregate["excessResidualPerExcessSharpness"]["mean"] == moving["excessResidualPerExcessSharpness"]
    assert aggregate["blurControl1p0OverReference"]["min"] == moving["blurControl1p0OverReference"]


def test_a_model_exactly_as_sharp_as_catmull_rom_writes_valid_json(temporal):
    class Catmull(torch.nn.Module):
        def forward(self, lr):
            return temporal.tool.catmull_rom_2x(lr)

    report = temporal.run({"moving": MOVING}, Catmull())

    assert report["perClip"]["moving"]["neuralOverCatmullResidual"] == 1
    assert report["perClip"]["moving"]["excessResidualPerExcessSharpness"] is None
    assert report["aggregate"]["excessResidualPerExcessSharpness"]["mean"] is None


def test_an_unknown_condition_is_named_and_writes_no_report(temporal):
    with pytest.raises(SystemExit, match="h264_typo"):
        temporal.run({"moving": MOVING}, Nearest(), condition="h264_typo")
    assert not temporal.out.exists()


def run_visual(monkeypatch, tmp_path: Path, *extra: str) -> Path:
    tool = load_tool("captured-visual.py", monkeypatch)
    write_clip(tmp_path, "clip", MOVING)
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"model": "stub.json", "perClip": [{
        "id": "clip", "category": "texture",
        "conditions": {"h264_typical": {"clipMeanDiffVsCatmull": {"psnr": 0.5}}},
    }]}))
    out = tmp_path / "sheets"
    monkeypatch.setattr(tool, "load_model", lambda _path: (Nearest(), {}))
    monkeypatch.setattr(sys, "argv", ["captured-visual.py", "--model", "stub.json", "--results", str(results),
                                      "--root", str(tmp_path), "--out", str(out), *extra])
    assert tool.main() == 0
    return out


def test_the_crop_rule_describes_the_crops_that_were_rendered(monkeypatch, tmp_path):
    out = run_visual(monkeypatch, tmp_path, "--crop", "32", "--zoom", "2")

    index = strict_json(out / "index.json")
    assert index["images"][0]["crop"][2:] == [32, 32]
    with Image.open(out / index["images"][0]["file"]) as sheet:
        assert sheet.width == 4 * 32 * 2
    assert "32 px, 2x nearest" in index["cropRule"]


def test_visual_names_a_condition_with_no_scores(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="h264_typo"):
        run_visual(monkeypatch, tmp_path, "--condition", "h264_typo")


def seed_report(monkeypatch, tmp_path: Path, psnrs: list[float]) -> dict:
    tool = load_tool("aggregate-seeds.py", monkeypatch)
    for seed in range(len(psnrs)):
        (tmp_path / f"seed{seed}.json").write_text(json.dumps({"training": {"seed": seed}}))

    def score(path: str, *_args) -> dict:
        psnr = psnrs[int(Path(path).stem.removeprefix("seed"))]
        metric = {"psnr": {"mean": psnr}, "ssim": {"mean": 0.9}}
        return {"summary": {"neural": metric, "catmull_rom": metric, "bilinear": metric}, "images": 1,
                "neuralOverCatmullRom": {"psnrDb": 0.1, "ssim": 0.01, "winsOf": "1/1"}}

    out = tmp_path / "aggregate.out"
    monkeypatch.setattr(tool, "score", score)
    monkeypatch.setattr(sys, "argv", ["aggregate-seeds.py", "--models", str(tmp_path / "seed*.json"),
                                      "--sets", "val", "--out", str(out)])
    assert tool.main() == 0
    return strict_json(out)["aggregate"]["val"]["neuralPsnr"]


def test_one_seed_has_no_measured_noise_floor(monkeypatch, tmp_path, capsys):
    assert seed_report(monkeypatch, tmp_path, [30.0])["std"] is None
    assert "not measured" in capsys.readouterr().out


def test_two_seeds_report_their_sample_deviation(monkeypatch, tmp_path, capsys):
    assert seed_report(monkeypatch, tmp_path, [30.0, 32.0])["std"] == pytest.approx(2 ** 0.5)
    assert "1.414" in capsys.readouterr().out


@pytest.mark.parametrize("shards", ["0", "-2"])
def test_splitting_into_no_shards_fails(monkeypatch, tmp_path, shards):
    tool = load_tool("corpus-shard.py", monkeypatch)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [{"id": "a"}]}))
    assert tool.split(str(manifest), int(shards), str(tmp_path / "shards")) != 0
