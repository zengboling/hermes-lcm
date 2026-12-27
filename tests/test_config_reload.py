"""Edited settings take effect at the next compaction decision, per profile."""
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("hermes_cli.env_loader")

from hermes_lcm import config_reload
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

WINDOW = 100_000


def _write(path: Path, text: str) -> None:
    path.write_text(text)
    old = time.time() - 60  # past the settle window
    os.utime(path, (old, old))


class Profile:
    def __init__(self, home: Path):
        self.home = home
        home.mkdir(mode=0o700)
        self.env("LCM_FRESH_TAIL_COUNT=32\n")
        self.yaml("lcm:\n  context_threshold: 0.8\n")
        self.engine = LCMEngine(config=config_reload.load_home_config(str(home)), hermes_home=str(home))
        self.engine.enable_config_reload()
        self.engine.update_model("m", WINDOW, provider="p")

    def env(self, text: str) -> None:
        _write(self.home / ".env", text)

    def yaml(self, text: str) -> None:
        _write(self.home / "config.yaml", text)


@pytest.fixture
def make(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("LCM_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    return lambda name="a": Profile(tmp_path / name)


def test_threshold_edit_applies_to_the_same_decision(make):
    p = make()
    assert not p.engine.should_compress(60_000)
    p.yaml("lcm:\n  context_threshold: 0.5\n")
    assert p.engine.should_compress(60_000)
    assert p.engine.threshold_tokens == 50_000


def test_preflight_reads_the_edit(make):
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=7\n")
    p.engine.should_compress_preflight([{"role": "user", "content": "hi"}])
    assert p.engine._config.fresh_tail_count == p.engine.protect_last_n == 7


def test_profiles_do_not_see_each_other_or_the_process_environment(make, monkeypatch):
    a, b = make("a"), make("b")
    a.env("LCM_SUMMARY_FALLBACK_MODELS=x/one\n")
    # What a shared gateway holds after loading its launch profile.
    monkeypatch.setenv("HERMES_HOME", str(a.home))
    a.engine.should_compress(1)
    b.engine.should_compress(1)
    assert a.engine._config.summary_fallback_models == ["x/one"]
    assert b.engine._config.summary_fallback_models == []
    assert b.engine._config.fresh_tail_count == 32


def test_removed_setting_returns_to_default(make):
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=7\n")
    p.engine.should_compress(1)
    p.env("OTHER=1\n")
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == LCMConfig().fresh_tail_count


@pytest.mark.parametrize("env, yaml", [
    ("LCM_FRESH_TAIL_COUNT=many\n", None),
    ("LCM_LEAF_CHUNK_TOKENS=0\n", None),
    ("LCM_CONTEXT_THRESHOLD=nan\n", None),
    (None, "lcm: [unclosed\n"),
    (None, "lcm:\n  context_threshold: 85\n"),
    (None, "lcm:\n  context_threshold: high\n"),
])
def test_invalid_edit_keeps_running_settings_and_logs_once(make, caplog, env, yaml):
    p = make()
    p.engine.should_compress(1)
    before = p.engine._config
    if env:
        p.env(env)
    else:
        p.yaml(yaml)
    p.engine.should_compress(1)
    p.engine.should_compress(1)
    assert p.engine._config is before and p.engine.threshold_tokens == 80_000
    assert caplog.text.count("not reloaded") == 1
    assert p.engine.get_status()["config_reload"]["error"]
    p.env("LCM_FRESH_TAIL_COUNT=9\n")
    p.yaml("lcm:\n  context_threshold: 0.6\n")
    p.engine.should_compress(1)
    assert (p.engine._config.fresh_tail_count, p.engine.threshold_tokens) == (9, 60_000)
    assert not p.engine.get_status()["config_reload"]["error"]


def test_deleted_file_keeps_running_settings(make):
    p = make()
    p.engine.should_compress(1)
    (p.home / "config.yaml").unlink()
    p.engine.should_compress(1)
    assert p.engine.threshold_tokens == 80_000


def test_one_compaction_uses_one_configuration(make, monkeypatch):
    p = make()
    p.engine.should_compress(1)
    during = []

    def impl(messages, **_):
        p.env("LCM_FRESH_TAIL_COUNT=5\n")
        p.engine.should_compress(1)
        during.append(p.engine._config.fresh_tail_count)
        return messages

    monkeypatch.setattr(p.engine, "_compress_impl", impl)
    p.engine.compress([{"role": "user", "content": "x"}])
    assert during == [32]
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 5


def test_failed_compaction_releases_the_configuration(make, monkeypatch):
    p = make()
    p.engine.should_compress(1)

    def boom(*_, **__):
        raise RuntimeError

    monkeypatch.setattr(p.engine, "_compress_impl", boom)
    with pytest.raises(RuntimeError):
        p.engine.compress([{"role": "user", "content": "x"}])
    p.env("LCM_FRESH_TAIL_COUNT=5\n")
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 5


def test_storage_setting_is_reported_not_applied(make, caplog):
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=32\nLCM_DATABASE_PATH=/elsewhere.db\n")
    p.engine.should_compress(1)
    assert p.engine._config.database_path == ""
    assert p.engine.get_status()["config_reload"]["restart_required"] == ["database_path"]
    assert "need a restart" in caplog.text


def test_new_agent_starts_with_the_edit(make):
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=6\n")
    clone = p.engine.clone_for_agent()
    assert clone._config.fresh_tail_count == 6
    p.env("LCM_FRESH_TAIL_COUNT=8\n")
    clone.should_compress(1)
    assert clone._config.fresh_tail_count == 8


def test_host_ceiling_survives_a_reload(make):
    p = make()
    p.engine._aux_context_ceiling = p.engine.threshold_tokens = 40_000
    p.yaml("lcm:\n  context_threshold: 0.7\n")
    p.engine.should_compress(1)
    assert p.engine.threshold_tokens == 40_000
    p.engine.update_model("other", WINDOW, provider="p")
    assert p.engine.threshold_tokens == 70_000


def test_unchanged_files_are_not_parsed_again(make, monkeypatch):
    p = make()
    p.engine.should_compress(1)
    monkeypatch.setattr(config_reload, "_parse", lambda _: pytest.fail("parsed again"))
    p.engine.should_compress(1)


def test_manually_built_engine_never_reads_files(tmp_path):
    engine = LCMEngine(config=LCMConfig(fresh_tail_count=3), hermes_home=str(tmp_path))
    _write(tmp_path / ".env", "LCM_FRESH_TAIL_COUNT=9\n")
    engine.should_compress(1)
    assert engine._config.fresh_tail_count == 3
