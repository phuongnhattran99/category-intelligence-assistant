"""The intent prompts the app sends are the ones the gate pins.

eval/thresholds.toml [intent] holds the SHA-256 of the two intent prompts that
were measured, and eval/gate.py fails a results file whose answers carry other
hashes. These tests hold the prompt files, the hashes the app computes and the
pinned hashes together, so a prompt cannot change without its pin changing too.
"""

import hashlib
import tomllib
from pathlib import Path

import pytest

from app.agent import intent

ROOT = Path(__file__).resolve().parents[1]
PINNED = tomllib.loads((ROOT / "eval/thresholds.toml").read_text(encoding="utf-8"))["intent"]
NAMES = ("a3", "a4")


@pytest.mark.parametrize("name", NAMES)
def test_the_prompt_file_has_the_pinned_hash(name):
    text = (ROOT / "app/agent/prompts" / f"intent_{name}.txt").read_bytes()
    assert hashlib.sha256(text).hexdigest() == PINNED[f"prompt_{name}_sha256"]


@pytest.mark.parametrize("name", NAMES)
def test_the_app_sends_the_pinned_prompt(name):
    assert intent.PROMPT_SHA256[name] == PINNED[f"prompt_{name}_sha256"]


def test_every_pinned_prompt_is_one_the_app_has():
    assert set(PINNED) == {f"prompt_{name}_sha256" for name in intent.PROMPT_SHA256}
