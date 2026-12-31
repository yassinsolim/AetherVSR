"""Regressions in the tools that choose training data and certify its models."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))


def load(script: str):
    spec = importlib.util.spec_from_file_location(script.replace("-", "_"), TOOLS / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(module, monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["tool", *map(str, arguments)])
    return module.main()


# --- m7-equivalence ---------------------------------------------------------


@pytest.mark.parametrize("broken", [0, 1, 2])
def test_a_non_finite_boundary_fails_the_equivalence_gate(tmp_path, monkeypatch, broken):
    tool = load("m7-equivalence")
    original, calls = tool.RepAetherSR.fuse, []

    def fuse(self):
        fused = original(self)
        if len(calls) == broken:
            fused.head.bias.data[0] = float("nan")
        calls.append(None)
        return fused

    monkeypatch.setattr(tool.RepAetherSR, "fuse", fuse)
    out = tmp_path / "report.json"
    assert call(tool, monkeypatch, "--rungs", "R1", "--out", out) == 1

    def refuse(name):
        raise AssertionError(f"{name} is not JSON")

    report = json.loads(out.read_text(encoding="utf-8"), parse_constant=refuse)
    assert report["passed"] is False
    assert report["worstBoundaryError"] is None
    assert [b["multiBranchVsFused"] is None for b in report["boundaries"]] == [
        i == broken for i in range(3)]


def test_equivalence_accepts_spaces_between_rungs(tmp_path, monkeypatch):
    out = tmp_path / "report.json"
    assert call(load("m7-equivalence"), monkeypatch, "--rungs", "R1, R2", "--seeds", "0", "--out", out) == 0
    assert [b["rung"] for b in json.loads(out.read_text(encoding="utf-8"))["boundaries"]] == ["R1", "R2"]


# --- make-subset ------------------------------------------------------------


def write_pairs(directory: Path, clips: dict[str, str]) -> None:
    directory.mkdir()
    index = [{"clip": clip, "creator": creator, "category": "x", "crf": 20, "patches": 2}
             for clip, creator in clips.items()]
    (directory / "pairs.json").write_text(json.dumps({
        "structure": "s", "x264params": "p", "crfDistribution": "d", "preset": "medium", "seed": 1,
        "sequenceFrames": 2, "hrSize": 4, "lrSize": 2, "sourceManifest": "m", "index": index,
    }), encoding="utf-8")
    n = 2 * len(clips)
    torch.save({"lr": torch.zeros(n, 3, 2, 2), "hr": torch.zeros(n, 3, 4, 4)}, directory / "all.pt")


def make_subset(tmp_path, monkeypatch, train: dict[str, str], val: dict[str, str], ids: list[str]) -> int:
    write_pairs(tmp_path / "train", train)
    write_pairs(tmp_path / "val", val)
    (tmp_path / "subsets.json").write_text(json.dumps(
        {"scales": {f"N{len(ids)}": {"ids": ids}}, "diversityArms": {}}), encoding="utf-8")
    return call(load("make-subset"), monkeypatch, "--pairs", tmp_path / "train",
                "--val-pairs", tmp_path / "val", "--subsets", tmp_path / "subsets.json",
                "--select", f"N{len(ids)}", "--out", tmp_path / "out")


def test_subset_with_unprepared_clips_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="1 of 2 clips have no patches.*: b$"):
        make_subset(tmp_path, monkeypatch, {"a": "Ann"}, {"v": "Vic"}, ["a", "b"])
    assert not (tmp_path / "out").exists()


def test_subset_sharing_a_creator_with_validation_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="shares creators with validation: ann$"):
        make_subset(tmp_path, monkeypatch, {"a": "Foto: Ann", "b": "Bob"}, {"v": "Ann"}, ["a", "b"])
    assert not (tmp_path / "out").exists()


def test_an_unselected_clip_may_share_a_creator_with_validation(tmp_path, monkeypatch):
    assert make_subset(tmp_path, monkeypatch, {"a": "Ann", "b": "Bob"}, {"v": "Ann"}, ["b"]) == 0
    meta = json.loads((tmp_path / "out" / "pairs.json").read_text(encoding="utf-8"))
    assert (meta["trainClips"], meta["valClips"], meta["trainPatches"]) == (["b"], ["v"], 2)


# --- corpus-subsets, corpus-report ------------------------------------------


def test_scales_are_nested_whatever_order_they_are_given_in(tmp_path, monkeypatch):
    clips = [{"id": f"c{i}", "category": "ab"[i % 2], "creator": f"p{i}"} for i in range(6)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": clips}), encoding="utf-8")
    written = []
    for scales in ("2,4", "4,2,4"):
        out = tmp_path / f"{len(written)}.json"
        assert call(load("corpus-subsets"), monkeypatch, "--manifest", manifest,
                    "--scales", scales, "--out", out) == 0
        written.append(json.loads(out.read_text(encoding="utf-8")))
    assert written[0] == written[1]
    assert list(written[0]["scales"]) == ["N2", "N4", "N6"]


def test_unlabelled_clips_keep_their_creators():
    result = load("corpus-report").report({"clips": [
        {"creator": "Ann"}, {"creator": "Bob", "category": ""}, {"creator": "Cy", "category": "rail"}]})
    assert result["creatorsPerCategory"] == {"rail": 1, "unlabelled": 2}


# --- oracle-crf34 -----------------------------------------------------------


def test_an_unprepared_condition_is_refused_before_the_oracle_loads(tmp_path, monkeypatch):
    ids = [f"clip{i}" for i in range(10)]
    (tmp_path / "FROZEN.json").write_text(json.dumps({"clipIds": ids}), encoding="utf-8")
    (tmp_path / "prepared.json").write_text(json.dumps(
        {"clips": [{"id": i, "category": "x"} for i in ids]}), encoding="utf-8")
    for clip in ids:
        (tmp_path / "clips" / clip / "decoded" / "h264_poor").mkdir(parents=True)
    tool = load("oracle-crf34")

    def loaded(*_):
        raise AssertionError("the oracle was loaded")

    monkeypatch.setattr(tool, "load_oracle", loaded)
    with pytest.raises(SystemExit, match="'h264_tipical' is not prepared"):
        call(tool, monkeypatch, "--root", tmp_path, "--conditions", "h264_poor,h264_tipical",
             "--model", ROOT / "public/models/aethersr-c16d2-realistic.json")


# --- visual-compare ---------------------------------------------------------


def test_sources_with_the_same_name_get_separate_sheets(tmp_path, monkeypatch):
    sources = []
    for folder, colour in (("a", (200, 30, 30)), ("b", (30, 30, 200))):
        (tmp_path / folder).mkdir()
        sources.append(tmp_path / folder / "scene.png")
        Image.new("RGB", (160, 160), colour).save(sources[-1])
    out = tmp_path / "out"
    assert call(load("visual-compare"), monkeypatch, "--model", ROOT / "public/models/aethersr-c16d2.json",
                "--sources", ",".join(map(str, sources)), "--profile", "box", "--out", out) == 0
    images = json.loads((out / "index.json").read_text(encoding="utf-8"))["images"]
    assert [i["file"] for i in images] == ["scene-box.png", "scene-box-2.png"]
    for entry, dominant in zip(images, (0, 2)):
        with Image.open(out / entry["file"]) as sheet:
            pixel = sheet.getpixel((sheet.width - 50, 200))
        assert max(range(3), key=pixel.__getitem__) == dominant


# --- run-seeds --------------------------------------------------------------


def find_bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # `bash` on the Windows path is usually WSL, which cannot see these paths.
    git = shutil.which("git")
    candidates = [parent / "bin" / "bash.exe" for parent in Path(git).parents] if git else []
    return next((str(c) for c in candidates if c.exists()), None)


@pytest.mark.skipif(find_bash() is None, reason="needs bash")
def test_an_interrupted_seed_is_trained_again(tmp_path):
    trainer = tmp_path / "trainer.sh"
    trainer.write_bytes(b"""#!/usr/bin/env bash
while [ "$1" != --out ]; do shift; done
printf '{"cut' > "$2"
[ -f "$INTERRUPT" ] && exit 1
printf '{"whole": true}' > "$2"
""")
    trainer.chmod(0o755)
    interrupt, out = tmp_path / "interrupt", tmp_path / "models"
    interrupt.touch()

    def run():
        return subprocess.run(
            [find_bash(), (TOOLS / "run-seeds.sh").as_posix(), "box", out.as_posix(), "1"],
            env={**os.environ, "AETHER_PY": trainer.as_posix(), "INTERRUPT": interrupt.as_posix()},
            capture_output=True, text=True)

    assert run().returncode != 0
    assert not (out / "seed1.json").exists()
    interrupt.unlink()
    assert run().returncode == 0
    assert json.loads((out / "seed1.json").read_text(encoding="utf-8")) == {"whole": True}
    assert "already trained" in run().stdout
