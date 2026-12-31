"""Assembly must keep evaluation clips and restricted licences out of training."""
import collections
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from corpus_schema import licence_ok

SCRIPT = Path(__file__).with_name("corpus-assemble.py")
REPOSITORY = SCRIPT.parent.parent
EVALUATION_SETS = ("captured", "captured-faces", "captured-val", "captured-val-m7", "captured-confirm")

spec = importlib.util.spec_from_file_location("corpus_assemble", SCRIPT)
assembler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assembler)


def candidate(title, **fields):
    return {"title": title, "source_url": f"https://example.invalid/{title}", "category": "texture",
            "creator": f"creator of {title}", "licence": "CC BY 4.0", "width": 3840, "height": 2160,
            **fields}


@pytest.fixture
def assemble(tmp_path, monkeypatch):
    """Run the tool on pools of candidates, from a directory that is not the repository."""
    def run(*pools, validation=None):
        for number, candidates in enumerate(pools):
            (tmp_path / f"pool{number}.json").write_text(json.dumps({"candidates": candidates}))
        outputs = {role: tmp_path / role / "manifest.json" for role in ("training", "validation", "confirmation")}
        if validation is not None:
            outputs["validation"] = validation
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", [
            str(SCRIPT), "--pools", str(tmp_path / "pool*.json"), "--report", str(tmp_path / "report.json"),
            "--out-train", str(outputs["training"]), "--out-val", str(outputs["validation"]),
            "--out-confirm", str(outputs["confirmation"]),
        ])
        assert assembler.main() == 0
        roles = {role: json.loads(path.read_text())["clips"] for role, path in outputs.items()}
        return roles, json.loads((tmp_path / "report.json").read_text())
    return run


@pytest.mark.parametrize("name", EVALUATION_SETS)
def test_a_rediscovered_evaluation_clip_is_rejected(assemble, name):
    clips = json.loads((REPOSITORY / "data" / name / "manifest.json").read_text(encoding="utf-8"))["clips"]
    found = [candidate(f"rediscovered {i}", source_url=clip["source_url"]) for i, clip in enumerate(clips)]
    roles, report = assemble(found)
    assert not any(roles.values())
    assert {r["reason"] for r in report["rejected"]} == {"already in an evaluation corpus"}
    assert len(report["rejected"]) == len(clips)


def test_only_the_evaluation_set_being_rewritten_is_released(assemble, tmp_path, monkeypatch):
    root = tmp_path / "repository"
    for name in EVALUATION_SETS:
        path = root / "data" / name / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"clips": [candidate(f"{name} clip")]}))
    monkeypatch.setattr(assembler, "ROOT", str(root))
    _, report = assemble([candidate(f"{name} clip") for name in EVALUATION_SETS],
                         validation=root / "data" / "captured-val" / "manifest.json")
    assert {r["title"] for r in report["rejected"]} == {
        f"{name} clip" for name in EVALUATION_SETS if name != "captured-val"}


def test_an_unreadable_evaluation_set_stops_the_assembly(assemble, tmp_path, monkeypatch):
    monkeypatch.setattr(assembler, "ROOT", str(tmp_path / "no-repository-here"))
    with pytest.raises(FileNotFoundError):
        assemble([candidate("any")])


def test_one_creator_cannot_exceed_a_role_budget_and_no_clip_disappears(assemble):
    clips = [candidate(f"wall {i}", creator="one operator") for i in range(5)]
    clips += [candidate(f"other {i}", creator="another operator", category="nature") for i in range(5)]
    roles, report = assemble(clips)
    for role in ("validation", "confirmation"):
        counts = collections.Counter(c["category"] for c in roles[role])
        assert max(counts.values(), default=0) <= assembler.TARGETS[role]["perCategory"]
    accounted = [c["title"] for role in roles.values() for c in role]
    accounted += [c["title"] for c in report["cappedByCreatorLimit"] + report["heldBackByRoleBudget"]]
    assert sorted(accounted) == sorted(c["title"] for c in clips)


def test_a_duplicate_known_only_through_another_duplicate_is_dropped(assemble):
    _, report = assemble(
        [candidate("first", pageid=7)],
        [candidate("renamed", pageid=7)],
        [candidate("again", source_url="https://example.invalid/renamed")],
    )
    assert report["afterDedupe"] == 1
    assert [d["title"] for d in report["duplicatesDropped"]] == ["renamed", "again"]


@pytest.mark.parametrize("licence", [
    "CC BY-NC-ND 4.0", "CC BY-NC 4.0", "CC BY-ND 3.0", "CC BY Non-Commercial 4.0", "CC BY-NonCommercial 4.0",
    "CC BY-NoDerivs 3.0", "CC BY-NoDerivatives 4.0", "CC BY 4.0 (no derivatives)", "CC BY Non-Derivative", "", None,
])
def test_restricted_licences_are_refused(licence):
    assert not licence_ok(licence)


@pytest.mark.parametrize("licence", [
    "CC BY 2.5 au", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 3.0", "CC BY-SA 4.0", "CC0", "Public domain",
])
def test_licences_in_the_corpus_are_accepted(licence):
    assert licence_ok(licence)
