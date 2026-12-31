"""Corpus fetching and checking must fail when it could not check something."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading

from PIL import Image
import pytest

TOOLS = Path(__file__).parent


def load(script):
    spec = importlib.util.spec_from_file_location(script.replace("-", "_"), TOOLS / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def main(monkeypatch):
    def call(module, *arguments):
        monkeypatch.setattr(sys, "argv", ["tool", *map(str, arguments)])
        return module.main()
    return call


@pytest.fixture
def served(tmp_path):
    root = tmp_path / "served"
    root.mkdir()
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(root))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("pinned,code", [(b"original", 1), (b"served", 0)])
def test_fresh_download_is_checked_against_its_pin(tmp_path, served, main, pinned, code):
    root, url = served
    (root / "clip.webm").write_bytes(b"served")
    pin = hashlib.sha256(pinned).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [{
        "id": "clip", "licence": "CC0", "source_url": f"{url}/clip.webm",
        "source_file": "clip.webm", "source_sha256": pin,
    }]}), encoding="utf-8")
    out = tmp_path / "sources"

    assert main(load("fetch-captured"), "--manifest", manifest, "--out", out) == code
    written = json.loads(manifest.read_text(encoding="utf-8"))
    assert written["clips"][0]["source_sha256"] == pin
    assert len(written["fetch_summary"]["mismatched"]) == code
    assert (out / "clip.webm").exists() == (code == 0)


def test_corpus_minimum_size_applies_to_the_saved_image(tmp_path, served, main, monkeypatch):
    root, url = served
    licence = {"LicenseShortName": {"value": "CC0"}}
    pages = []
    for name, original, saved in (("wide", (6000, 1200), (1400, 280)), ("fits", (2800, 2000), (1400, 1000))):
        Image.new("RGB", saved).save(root / f"{name}.jpg")
        pages.append((f"File:{name}.jpg", {
            "width": original[0], "height": original[1], "thumbwidth": saved[0], "thumbheight": saved[1],
            "thumburl": f"{url}/{name}.jpg", "extmetadata": licence,
            "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{name}.jpg",
        }))
    module = load("fetch-corpus")
    monkeypatch.setattr(module, "iter_candidates", lambda batch, pages_limit: iter(pages))

    main(module, "--out", tmp_path / "corpus", "--count", 2, "--min-side", 640)
    images = json.loads((tmp_path / "corpus" / "manifest.json").read_text(encoding="utf-8"))["images"]
    assert [(image["title"], image["width"], image["height"]) for image in images] == [("File:fits.jpg", 1400, 1000)]
    assert images[0]["descriptor_page"].endswith("/File:fits.jpg")


def test_unreadable_training_image_stops_the_duplicate_check(tmp_path):
    Image.new("RGB", (32, 32)).save(tmp_path / "readable.png")
    manifest = tmp_path / "manifest.json"
    module = load("fetch-independent-eval")

    manifest.write_text(json.dumps({"images": [{"file": "readable.png"}]}), encoding="utf-8")
    assert len(module.training_fingerprints(str(tmp_path), str(manifest))[2]) == 1

    manifest.write_text(json.dumps({"images": [{"file": "readable.png"}, {"file": "gone.png"}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 2 training images"):
        module.training_fingerprints(str(tmp_path), str(manifest))


def test_alignment_proof_fails_without_decoded_frames(tmp_path, main):
    (tmp_path / "prepared.json").write_text(json.dumps({"clips": [{"id": "clip"}]}), encoding="utf-8")
    out = tmp_path / "alignment.json"
    assert main(load("captured-align"), "--root", tmp_path, "--out", out) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["allClipsAligned"] is False
    assert [failure["clip"] for failure in report["failures"]] == ["clip"]


def test_degradation_sanity_fails_without_encode_evidence(tmp_path, main):
    (tmp_path / "pairs.json").write_text(json.dumps({
        "structure": "gop", "crfDistribution": "uniform", "encodeEvidence": [], "index": [],
    }), encoding="utf-8")
    out = tmp_path / "sanity.json"
    assert main(load("video-degrade-sanity"), "--pairs", tmp_path, "--out", out) == 1
    failures = json.loads(out.read_text(encoding="utf-8"))["failures"]
    assert any("encode evidence" in failure for failure in failures)


def test_quality_signal_names_missing_decoded_frames(tmp_path, main):
    curve = tmp_path / "curve.json"
    curve.write_text(json.dumps({
        "workRoot": str(tmp_path / "work"),
        "perClip": [{"clip": "clip", "crf": 26, "structure": "gop"}],
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 1 decoded folders are missing"):
        main(load("quality-signal"), "--model", tmp_path / "unused.json", "--curve", curve,
             "--out", tmp_path / "signal.json")
