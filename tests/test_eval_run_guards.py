"""eval.run stops before spending a run on a URL or a connection that cannot work (24/11)."""

import pytest

from eval import run


@pytest.mark.parametrize(
    "url", ["http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000"]
)
def test_private_with_a_local_url_stops_before_anything(url, capsys, monkeypatch):
    monkeypatch.setattr(run, "provenance", lambda *a: pytest.fail("must stop before AWS"))
    assert run.main(["--target", "private", "--url", url, "--out", "x.json"]) == 2
    assert "needs --url" in capsys.readouterr().err


def test_the_default_url_is_local():
    assert run.is_local("http://localhost:8000")
    assert not run.is_local("https://abc.lambda-url.us-west-2.on.aws/")


def _result(kind, error=None):
    return {"turns": [{"kind": kind, "error": error}]}


def test_all_errors_and_the_first_error():
    failed = [_result("error", {"message": "[Errno 61] Connection refused"})] * 5
    assert run.all_errors(failed)
    assert "Connection refused" in run.first_error(failed)
    assert not run.all_errors(failed[:4] + [_result("answer")])
    assert not run.all_errors([])


# The held-out file is checked against its recorded sha256 before anything else
# reads it or reaches AWS, and the items are parsed from the bytes that were checked.
HELD = '{"id": "X-01", "group": "X", "turns": ["q"], "expect": ["answer"]}\n'


def _held(tmp_path):
    path = tmp_path / "held.jsonl"
    path.write_text(HELD, encoding="utf-8")
    return path


def test_a_wrong_sha256_stops_before_anything(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run, "provenance", lambda *a: pytest.fail("must stop before AWS"))
    args = [
        "--target",
        "local",
        "--out",
        str(tmp_path / "o.json"),
        "--golden",
        str(_held(tmp_path)),
    ]
    assert run.main([*args, "--golden-sha256", "0" * 64]) == 2
    assert "sha256" in capsys.readouterr().err


def test_a_missing_file_stops_too(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run, "provenance", lambda *a: pytest.fail("must stop before AWS"))
    args = ["--target", "local", "--out", "o.json", "--golden", str(tmp_path / "none.jsonl")]
    assert run.main([*args, "--golden-sha256", "0" * 64]) == 2
    assert "STOP" in capsys.readouterr().err


def test_the_right_sha256_passes_and_the_items_come_from_the_checked_bytes(tmp_path):
    import hashlib

    path = _held(tmp_path)
    expected = hashlib.sha256(HELD.encode()).hexdigest()
    data, digest = run.golden_bytes(path, expected.upper())
    assert digest == expected
    path.write_text("changed after the check\n", encoding="utf-8")
    items = run.load_items(None, path, data.decode("utf-8"))
    assert [i["id"] for i in items] == ["X-01"]


def test_without_an_expected_sha256_the_digest_is_still_recorded(tmp_path):
    data, digest = run.golden_bytes(_held(tmp_path), None)
    assert data.decode() == HELD and len(digest) == 64
