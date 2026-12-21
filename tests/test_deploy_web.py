"""The site upload (scripts/deploy_web.py): only the listed files, with their types."""

import pytest

from scripts.deploy_web import FILES, WEB, main, uploads


def test_every_file_of_the_site_is_listed_and_nothing_else():
    on_disk = {p.relative_to(WEB).as_posix() for p in WEB.rglob("*") if p.is_file()}
    assert on_disk == set(FILES)


def test_types_are_what_browsers_need():
    kinds = {key: kind for _, key, kind in uploads()}
    assert kinds["index.html"].startswith("text/html")
    assert kinds["app.js"].startswith("text/javascript")
    assert kinds["styles.css"].startswith("text/css")
    assert {kinds[k] for k in kinds if k.endswith(".woff2")} == {"font/woff2"}


def test_each_font_ships_with_its_licence_and_the_page_uses_it():
    css = (WEB / "styles.css").read_text()
    for font, licence, family in [
        ("InterVariable-latin.woff2", "OFL-Inter.txt", '"Inter"'),
        ("JetBrainsMono-latin.woff2", "OFL-JetBrainsMono.txt", '"JetBrains Mono"'),
    ]:
        assert (WEB / "fonts" / font).read_bytes()[:4] == b"wOF2"
        assert "SIL Open Font License" in (WEB / "fonts" / licence).read_text()
        assert f'url("fonts/{font}")' in css and f"font-family: {family}" in css


def test_a_missing_file_stops_before_any_upload(tmp_path):
    (tmp_path / "index.html").write_text("x")
    with pytest.raises(SystemExit, match="STOP: missing"):
        uploads(tmp_path)


def test_dry_run_calls_no_aws(capsys):
    assert main(["--bucket", "b", "--dry-run"]) == 0
    assert capsys.readouterr().out.count("would upload") == len(FILES)


def test_the_page_posts_with_the_body_hash_and_warms_the_function():
    js = (WEB / "app.js").read_text()
    assert '"x-amz-content-sha256": await sha256Hex(body)' in js
    assert 'fetch("/ready"' in js
    html = (WEB / "index.html").read_text()
    assert "Forecast sofa revenue for next quarter" in html  # the sample that must be refused
