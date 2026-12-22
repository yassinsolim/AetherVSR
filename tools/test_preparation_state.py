"""Preparation must report what it left out and never reuse another run's output."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


captured = load("captured")
corpus_prepare = load("corpus-prepare")
m55_validate = load("m55-validate")


def test_captured_reports_a_missing_source(tmp_path, monkeypatch):
    clip = {"id": "gone", "category": "nature", "source_file": "gone.webm", "start_seconds": 0}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [clip]}))
    monkeypatch.setattr(captured, "FFMPEG", sys.executable)  # present, and never started
    monkeypatch.setattr(captured, "ffmpeg_version", lambda: "not run")
    monkeypatch.setattr(sys, "argv", ["captured.py", "--root", str(tmp_path), "--manifest", str(manifest)])
    assert captured.main() == 1
    assert [s["id"] for s in json.loads((tmp_path / "prepared.json").read_text())["skipped"]] == ["gone"]


def test_a_short_clip_is_recorded_and_stale_tensors_are_removed(tmp_path, monkeypatch):
    clip = {"id": "short", "title": "File:Short.webm", "category": "nature", "duration": 2.0,
            "source_url": "https://example.invalid/short.webm"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [clip]}))
    out = tmp_path / "prepared"
    out.mkdir()
    (out / "all.pt").write_bytes(b"tensors of an earlier run")
    monkeypatch.setattr(corpus_prepare, "api_info", lambda *args: {clip["title"]: {"sha1": "a", "size": 1}})
    monkeypatch.setattr(corpus_prepare, "prefix_hash", lambda *args: ("b", 1))
    monkeypatch.setattr(corpus_prepare.time, "sleep", lambda *args: None)
    monkeypatch.setattr(corpus_prepare, "extract_hr", lambda *args: pytest.fail("decoded a clip that is too short"))
    monkeypatch.setattr(sys, "argv", ["corpus-prepare.py", "--manifest", str(manifest), "--out", str(out)])
    assert corpus_prepare.main() == 1
    failed = json.loads((out / "pairs.json").read_text())["clipsFailed"]
    assert [f["clip"] for f in failed] == ["short"]
    assert "duration" in failed[0]["reason"]
    assert not (out / "all.pt").exists()


@pytest.fixture
def common_set(tmp_path, monkeypatch):
    """Build the validation cache and return the ffmpeg commands that needed."""
    source = tmp_path / "clip.webm"
    source.write_bytes(b"source")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [{"id": "clip", "source_file": source.name}]}))
    commands = []

    def fake_ffmpeg(cmd):
        commands.append(cmd)
        for number in range(1, m55_validate.SEQ_FRAMES + 1) if "%04d" in cmd[-1] else [0]:
            Path(cmd[-1].replace("%04d", f"{number:04d}")).write_bytes(b"")
    monkeypatch.setattr(m55_validate, "run", fake_ffmpeg)

    def build(fps=24):
        commands.clear()
        m55_validate.build_common_set({"valClips": ["clip"]}, str(tmp_path), str(manifest),
                                      str(tmp_path / "cache"), [18, 34], fps)
        return len(commands)
    return source, build


def test_validation_frames_are_reused_only_for_the_same_inputs(common_set):
    source, build = common_set
    full = build()
    assert full == 5  # one decode of the source, then an encode and a decode per CRF
    assert build() == 0
    assert build(fps=30) == full
    stat = source.stat()
    source.write_bytes(b"edited")  # same length: only the modification time tells
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert build(fps=30) == full
    assert build(fps=30) == 0
