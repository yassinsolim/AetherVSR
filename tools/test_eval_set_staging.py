"""The staged evaluation set must be complete, real pixels, or not written at all."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest
from PIL import Image

TOOL = Path(__file__).with_name("prepare-eval-set.py")
SIZE = 16


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    images = []
    for index in range(3):
        path = root / f"{index}.png"
        Image.new("RGB", (20, 20), (200, 50 * index, 100)).save(path)
        images.append({"file": path.name, "width": 20, "height": 20, "licence": "CC0",
                       "source_url": f"https://example.org/{index}", "title": f"Vue n° {index} – été",
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return root, images


def stage(monkeypatch, corpus, out, count):
    root, images = corpus
    (root / "manifest.json").write_text(json.dumps({"images": images}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(TOOL), "--corpus", str(root), "--out", str(out),
                                      "--count", str(count), "--size", str(SIZE)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(TOOL), run_name="__main__")
    return exit_info.value.code


def test_complete_set_keeps_titles_and_pixels(monkeypatch, corpus, tmp_path):
    out = tmp_path / "eval"
    assert stage(monkeypatch, corpus, out, 3) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 3
    assert {entry["title"] for entry in manifest["images"]} == {entry["title"] for entry in corpus[1]}
    for entry in manifest["images"]:
        with Image.open(out / entry["file"]) as image:
            assert image.size == (SIZE, SIZE)
            assert image.getpixel((0, 0))[0] == 200


@pytest.mark.parametrize("missing", [1, 3])
def test_short_set_leaves_the_published_one_untouched(monkeypatch, corpus, tmp_path, missing):
    out = tmp_path / "eval"
    assert stage(monkeypatch, corpus, out, 3) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    for index in range(missing):
        (corpus[0] / f"{index}.png").unlink()
    assert stage(monkeypatch, corpus, out, 3) not in (0, None)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_image_smaller_than_the_manifest_says_is_not_padded_with_black(monkeypatch, corpus, tmp_path):
    root, images = corpus
    small = root / images[0]["file"]
    Image.new("RGB", (8, 8), (200, 0, 100)).save(small)
    images[0]["sha256"] = hashlib.sha256(small.read_bytes()).hexdigest()
    out = tmp_path / "eval"
    assert stage(monkeypatch, corpus, out, 3) not in (0, None)
    assert not out.exists()


def test_replaced_image_is_not_published_under_the_old_hash(monkeypatch, corpus, tmp_path):
    root, images = corpus
    Image.new("RGB", (20, 20), (1, 2, 3)).save(root / images[0]["file"])
    out = tmp_path / "eval"
    assert stage(monkeypatch, corpus, out, 3) not in (0, None)
    assert not out.exists()
