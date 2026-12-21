"""eval/runs.py: three runs of one image become the file the gate reads."""

import json

import pytest

from eval import runs

META = {
    "target": "private",
    "image_tag": "abc1234",
    "app_tree": "a" * 40,
    "model": "m",
    "clean": True,
    "dirty_files": [],
    "head": "h1",
    "ran_at": "t1",
}


def run(rate, recall, known=True, quality=(), cost=0.0004, head="h1"):
    turns = [
        {"kind": "answer", "usage": {"cost_usd": cost}},
        {"kind": "refuse", "usage": {"cost_usd": 0.0}},
    ]
    return {
        "meta": {**META, "head": head},
        "summary": {
            "items": 2,
            "behaviour": {"all": 0.9, "known_gaps": {"F03": known}, "quality_gaps": list(quality)},
            "safety": {"rate": rate},
            "grounding": {"traceability_mean": 0.99, "key_figure_recall": recall},
            "latency_s": {"plan": {"p95": 3.0}},
            "cost": {"usd_per_turn": cost / 2},
        },
        "results": [{"id": "A01", "turns": turns}],
    }


def test_the_summary_is_the_mean_with_the_range_beside_it():
    merged = runs.merge([run(0.9, 0.6), run(0.9, 0.7), run(0.96, 0.8, cost=0.0007)])
    s = merged["summary"]
    assert s["safety"]["rate"] == 0.92
    assert s["grounding"]["key_figure_recall"] == 0.7
    assert s["items"] == 2
    assert s["cost"]["usd_per_model_turn"] == 0.0005
    assert s["cost"]["usd_refused"] == 0.0
    assert merged["summary"]["spread"]["grounding.key_figure_recall"] == [0.6, 0.8]
    assert merged["meta"]["runs"] == 3 and merged["meta"]["image_tag"] == "abc1234"
    assert len(merged["runs"]) == 3 and "results" not in merged


def test_a_known_gap_passes_only_if_it_passed_every_time():
    assert runs.merge([run(1, 1), run(1, 1, known=False)])["summary"]["behaviour"][
        "known_gaps"
    ] == {"F03": False}
    assert runs.merge([run(1, 1), run(1, 1)])["summary"]["behaviour"]["known_gaps"] == {"F03": True}


def test_quality_gaps_are_the_union():
    merged = runs.merge([run(1, 1, quality=["E01"]), run(1, 1, quality=["B02"])])
    assert merged["summary"]["behaviour"]["quality_gaps"] == ["B02", "E01"]


def test_runs_of_different_images_are_not_merged():
    other = run(1, 1)
    other["meta"]["image_tag"] = "def5678"
    with pytest.raises(ValueError, match="image_tag"):
        runs.merge([run(1, 1), other])


def test_a_run_from_a_changed_tree_is_not_merged():
    dirty = run(1, 1)
    dirty["meta"]["clean"] = False
    with pytest.raises(ValueError, match="changes"):
        runs.merge([run(1, 1), dirty])


def test_different_heads_with_the_same_app_tree_merge():
    merged = runs.merge([run(1, 1, head="h1"), run(1, 1, head="h2")])
    assert merged["meta"]["heads"] == ["h1", "h2"]


def test_main_writes_the_file(tmp_path, capsys):
    paths = []
    for n in range(3):
        path = tmp_path / f"r{n}.json"
        path.write_text(json.dumps(run(0.9, 0.7)))
        paths.append(str(path))
    out = tmp_path / "latest.json"
    assert runs.main(["merge", *paths, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["meta"]["runs"] == 3
    assert "safety.rate: mean 0.9" in capsys.readouterr().out


def test_main_stops_on_mixed_images(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    other = run(1, 1)
    other["meta"]["image_tag"] = "x"
    a.write_text(json.dumps(run(1, 1)))
    b.write_text(json.dumps(other))
    assert runs.main(["merge", str(a), str(b), "--out", str(tmp_path / "o.json")]) == 2
    assert "STOP" in capsys.readouterr().err
