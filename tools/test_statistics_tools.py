"""Contracts for the scripts that turn measurements into published conclusions."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOOLS = Path(__file__).parent


@pytest.fixture(scope="module")
def conditions():
    spec = importlib.util.spec_from_file_location("compare_conditions", TOOLS / "compare-conditions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script, *arguments):
    return subprocess.run([sys.executable, str(TOOLS / script), *map(str, arguments)],
                          capture_output=True, text=True)


# Two-sided p of Student's t with 8 degrees of freedom, from published tables.
@pytest.mark.parametrize("t,p", [(0.0001, 0.99992), (0.01, 0.99227), (0.05, 0.96135),
                                 (1.0, 0.34659), (2.306, 0.05), (3.355, 0.01)])
def test_t_distribution_p_value(conditions, t, p):
    assert conditions._betainc(4, 0.5, 8 / (8 + t * t)) == pytest.approx(p, abs=2e-5)


def test_welch_on_constant_samples(conditions):
    assert conditions.welch([1.0, 1.0], [1.0, 1.0])[:2] == (0.0, 1.0)
    assert conditions.welch([1.0, 1.0], [2.0, 2.0])[1] == 0.0


@pytest.mark.parametrize("a,b", [([1.0, 2.0, 3.0], [11.0, 12.0, 13.0]),
                                 ([1.0, 2.0], [11.0, 12.0, 13.0, 14.0])])
def test_permutation_floor_is_reached_by_separated_groups(conditions, a, b):
    p, _, floor = conditions.permutation(a, b)
    assert p == pytest.approx(floor)


def confirm(tmp_path, cells, *arguments):
    source, out = tmp_path / "validation.json", tmp_path / "stats.json"
    source.write_text(json.dumps({"models": {"candidate": {"perCell": cells}}}), encoding="utf-8")
    result = run("m6-confirm-stats.py", "--validation", source, "--candidate", "candidate",
                 "--out", out, *arguments)
    return result, out


def cell(clip, crf, delta):
    return {"clip": f"clip{clip}", "category": "text", "crf": crf, "delta": delta, "psnr": 30 + delta}


def test_confirm_stats_pools_only_the_requested_tiers(tmp_path):
    cells = [cell(i, crf, delta) for i in range(3) for crf, delta in ((18, 1.0), (26, 2.0), (38, -9.0))]
    result, out = confirm(tmp_path, cells, "--tiers", "18,26")
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["vsCatmullRom"]["allTiers"]["mean"] == pytest.approx(1.5)
    assert report["byCategory"]["text"]["mean"] == pytest.approx(1.5)


def test_confirm_stats_rejects_an_unknown_baseline(tmp_path):
    result, out = confirm(tmp_path, [cell(i, 18, 1.0) for i in range(3)], "--tiers", "18",
                          "--baseline", "misspelt")
    assert result.returncode != 0
    assert "misspelt" in result.stderr
    assert not out.exists()


def test_confirm_stats_never_reports_a_sampled_p_of_zero(tmp_path):
    result, out = confirm(tmp_path, [cell(i, 18, 1.0 + i / 100) for i in range(24)], "--tiers", "18")
    assert result.returncode == 0, result.stderr
    stats = json.loads(out.read_text(encoding="utf-8"))["vsCatmullRom"]["crf18"]
    assert not stats["permutationExact"]
    assert stats["permutationP"] >= stats["smallestAttainableP"] > 0


def matched_quality(tmp_path, all_i, gop):
    source, out = tmp_path / "diagnostic.json", tmp_path / "matched.json"
    summary = {f"crf{crf}_{name}": {"meanInputPsnr": x, "meanDelta": y}
               for name, points in (("all_i", all_i), ("gop", gop))
               for crf, (x, y) in zip((18, 26, 34), points)}
    source.write_text(json.dumps({"summary": summary}), encoding="utf-8")
    result = run("gop-matched-quality.py", "--diagnostic", source, "--crfs", "18,26,34", "--out", out)
    return result, json.loads(out.read_text(encoding="utf-8")) if out.exists() else None


ALL_I = [(34.0, 0.4), (31.0, 0.3), (28.0, 0.2)]


@pytest.mark.parametrize("gop,answer", [
    ([(36.0, 0.9), (31.0, 0.8), (26.0, 0.7)], "No,"),
    ([(36.0, 0.1), (31.0, 0.0), (26.0, -0.1)], "Yes,"),
    ([(36.0, 0.9), (31.0, 0.3), (26.0, -0.3)], "Mixed,"),
    ([(46.0, 0.9), (41.0, 0.8), (36.0, 0.7)], "Not measured"),
])
def test_matched_quality_answer_follows_the_measurements(tmp_path, gop, answer):
    result, report = matched_quality(tmp_path, ALL_I, gop)
    assert result.returncode == 0, result.stderr
    assert report["answer"].startswith(answer)


def test_matched_quality_names_the_side_an_excluded_point_is_on(tmp_path):
    _, report = matched_quality(tmp_path, ALL_I, [(33.0, 0.5), (30.0, 0.4), (27.0, 0.3)])
    assert [point["inputPsnr"] for point in report["excluded"]] == [34.0]
    assert "above" in report["limitation"]
    assert "below" not in report["limitation"]


def test_matched_quality_rejects_an_empty_curve(tmp_path):
    result, report = matched_quality(tmp_path, ALL_I, [])
    assert result.returncode != 0
    assert "no gop cells" in result.stderr
    assert report is None
