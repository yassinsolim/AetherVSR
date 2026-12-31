"""ffmpeg metric runs: portable log paths and exact frame counts."""
import importlib.util
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

import videobench

FFMPEG = shutil.which("ffmpeg")
FILTERS = subprocess.run([FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True).stdout if FFMPEG else ""
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg is not installed")
needs_vmaf = pytest.mark.skipif("libvmaf" not in FILTERS, reason="ffmpeg has no libvmaf")


def frames(folder, images, start):
    folder.mkdir()
    for index, image in enumerate(images, start):
        Image.fromarray(image).save(folder / f"frame_{index:04d}.png")


@pytest.fixture
def noise():
    return list(np.random.default_rng(1).integers(0, 256, (4, 144, 256, 3), dtype=np.uint8))


@pytest.fixture
def sequences(tmp_path, monkeypatch, noise):
    """Two equal sequences, named relative to the working directory."""
    monkeypatch.setattr(videobench, "FFMPEG", FFMPEG)
    monkeypatch.chdir(tmp_path)
    frames(Path("distorted"), noise, 0)
    frames(Path("reference"), noise, 0)
    return "distorted", "reference"


@needs_ffmpeg
def test_psnr_and_ssim_of_equal_sequences(sequences):
    psnr, ssim = videobench.compare_sequences_psnr_ssim(*sequences, 4, 24)
    assert len(psnr) == 4
    assert ssim == pytest.approx([1.0] * 4)


@needs_vmaf
def test_vmaf_scores_every_frame(sequences):
    assert len(videobench.compute_vmaf(*sequences, 4, 24)) == 4


@needs_vmaf
def test_captured_vmaf_ignores_reference_frames_past_the_limit(tmp_path, monkeypatch, noise):
    path = Path(__file__).with_name("captured-metric-sanity.py")
    spec = importlib.util.spec_from_file_location("captured_metric_sanity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "FFMPEG", FFMPEG)
    frames(tmp_path / "distorted", noise[:3], 1)
    frames(tmp_path / "exact", noise[:3], 1)
    frames(tmp_path / "longer", [*noise[:3], np.zeros_like(noise[0])], 1)

    exact = module.vmaf_score(str(tmp_path / "exact"), str(tmp_path / "distorted"), 3)
    longer = module.vmaf_score(str(tmp_path / "longer"), str(tmp_path / "distorted"), 3)
    assert exact > 0
    assert longer == pytest.approx(exact)
