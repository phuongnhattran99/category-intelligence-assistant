"""Files the app reads at runtime must live in app/: the image copies app/ and
nothing else (Dockerfile), and a fresh clone has only what git tracks.

On 17/11 the category list was missing from git: `.gitignore` has `data/`,
which in git matches a directory of that name at any depth. Run in CI - a fresh
clone - this test fails if that ever happens again.
"""

from pathlib import Path

import app
from app.tools.catalog import DEFAULT_PATH, CategoryCatalog
from app.tools.query_sales import SQL_DIR, TEMPLATES

APP_DIR = Path(app.__file__).parent


def test_the_category_list_ships_with_the_app():
    assert DEFAULT_PATH.is_relative_to(APP_DIR)
    catalog = CategoryCatalog.load()
    # The milestone's two categories, at the levels week3-plan §0.3 measured.
    assert catalog.resolve("Sofas").level == 3
    assert catalog.resolve("Area Rugs").level == 2


def test_the_sql_templates_ship_with_the_app():
    assert SQL_DIR.is_relative_to(APP_DIR)
    assert all((SQL_DIR / f"{name}.sql").is_file() for name in TEMPLATES)
