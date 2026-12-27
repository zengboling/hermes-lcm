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
    monkeypatch.setattr(config_reload, "_HOMES", {})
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
    assert caplog.text.count("no edit is applied") == 1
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
    monkeypatch.setattr(config_reload, "_parse", lambda *_: pytest.fail("parsed again"))
    p.engine.should_compress(1)
    p.engine.clone_for_agent().should_compress(1)


@pytest.mark.parametrize("tail", ["OTHER={q}x{q}", "OTHER={q}"])  # line skipped, line swallowed
@pytest.mark.parametrize("quote", ["'", '"'])
@pytest.mark.parametrize("name", ["LCM_FRESH_TAIL_COUNT", "LCM_SUMMARY_MODEL", "LCM_CUSTOM_INSTRUCTIONS"])
def test_unclosed_quote_never_exposes_the_lines_after_it(make, caplog, quote, name, tail):
    caplog.set_level("DEBUG")
    p = make()
    p.env(f"{name}={quote}32\nOPENAI_API_KEY=sk-secret\n" + tail.format(q=quote) + "\n")
    p.engine.should_compress(1)
    status = p.engine.get_status()
    assert name in status["config_reload"]["error"]
    assert "sk-secret" not in caplog.text + repr(status) + repr(p.engine._config)
    config_reload._HOMES.clear()  # the same file at startup
    loaded = config_reload.load_home_config(str(p.home))
    assert "sk-secret" not in caplog.text + repr(loaded)


def test_empty_and_commented_settings_are_not_errors(make):
    p = make()
    p.env("# LCM_LEAF_CHUNK_TOKENS=x\nLCM_SUMMARY_MODEL=\nexport LCM_FRESH_TAIL_COUNT='7' # note\n")
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 7
    assert not p.engine.get_status()["config_reload"]["error"]


def test_values_are_not_echoed(make, caplog):
    caplog.set_level("DEBUG")
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=sk-secret\nLCM_SUMMARY_MODEL=sk-secret\n")
    p.yaml("lcm:\n  context_threshold: sk-secret\n")
    p.engine.should_compress(1)
    p.env("LCM_SUMMARY_MODEL=sk-secret\n")
    p.yaml("lcm:\n  context_threshold: 0.8\n")
    p.engine.should_compress(1)
    assert p.engine._config.summary_model == "sk-secret"
    assert "sk-secret" not in caplog.text


def _delete(p, name):
    (p.home / name).unlink()


@pytest.mark.parametrize("damage", [
    lambda p: _delete(p, ".env"),
    lambda p: _delete(p, "config.yaml"),
    lambda p: p.env(""),
    lambda p: p.yaml("\n"),
    lambda p: p.env("LCM_FRESH_TAIL_COUNT=bad\n"),
    lambda p: p.yaml("lcm: [unclosed\n"),
])
def test_agent_created_while_a_file_is_broken_runs_on_the_same_settings(make, caplog, damage):
    p = make()
    p.env("LCM_FRESH_TAIL_COUNT=7\n")  # newer than the registered prototype
    live = p.engine.clone_for_agent()
    damage(p)
    clones = [p.engine.clone_for_agent() for _ in range(3)]
    for engine in (live, *clones):
        engine.should_compress(1)
        assert (engine._config.fresh_tail_count, engine.threshold_tokens) == (7, 80_000)
        assert engine.get_status()["config_reload"]["error"]
    assert caplog.text.count("no edit is applied") == 1


def test_restored_file_clears_the_error(make, caplog):
    p = make()
    p.engine.should_compress(1)
    text = (p.home / "config.yaml").read_text()
    for _ in range(2):
        _delete(p, "config.yaml")
        p.engine.should_compress(1)
        assert p.engine.get_status()["config_reload"]["error"]
        p.yaml(text)
        p.engine.should_compress(1)
        assert not p.engine.get_status()["config_reload"]["error"]
    assert caplog.text.count("missing or empty") == 2


def test_process_environment_is_never_used_for_a_profile(make, monkeypatch, tmp_path):
    from hermes_cli import env_loader

    # The launch profile's .env put these into the process; the host peels them back.
    monkeypatch.setattr(env_loader, "environ_before_dotenv_all", dict)
    monkeypatch.setenv("LCM_SUMMARY_FALLBACK_MODELS", "launch/model")
    monkeypatch.setenv("LCM_DATABASE_PATH", "/launch/lcm.db")
    p = make("b")
    p.env("LCM_FRESH_TAIL_COUNT=9\n")
    p.engine.should_compress(1)
    bad = tmp_path / "bad"
    bad.mkdir()
    _write(bad / ".env", "LCM_FRESH_TAIL_COUNT=bad\nLCM_LEAF_CHUNK_TOKENS=1234\n")
    unreadable = tmp_path / "unreadable"
    (unreadable / ".env").mkdir(parents=True)
    for config in (p.engine._config, *(config_reload.load_home_config(str(h)) for h in (bad, unreadable))):
        assert config.summary_fallback_models == [] and config.database_path == ""
    assert config_reload.load_home_config(str(bad)).leaf_chunk_tokens == 1234


def test_engine_moved_to_another_profile_takes_its_settings(make):
    a, b = make("a"), make("b")
    a.env("LCM_SUMMARY_FALLBACK_MODELS=a/private\n")
    a.engine.should_compress(1)
    b.env("LCM_FRESH_TAIL_COUNT=bad\n")
    a.engine._hermes_home = str(b.home)
    a.engine.should_compress(1)
    assert a.engine._config.summary_fallback_models == []


def test_deployment_and_managed_values(make, monkeypatch, tmp_path):
    from hermes_cli import env_loader

    managed = tmp_path / "managed"
    managed.mkdir()
    _write(managed / ".env", "LCM_FRESH_TAIL_COUNT=11\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setattr(env_loader, "environ_before_dotenv_all", lambda: {"LCM_LEAF_CHUNK_TOKENS": "777"})
    monkeypatch.setattr(config_reload, "_exec_environ", lambda: {"LCM_LEAF_CHUNK_TOKENS": "777"})
    p = make()
    p.engine.should_compress(1)
    assert (p.engine._config.fresh_tail_count, p.engine._config.leaf_chunk_tokens) == (11, 777)
    _write(managed / ".env", "LCM_FRESH_TAIL_COUNT=12\n")
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 12


def test_compress_alone_reads_the_edit_even_after_an_unused_approval(make, monkeypatch):
    p = make()
    used = []
    monkeypatch.setattr(p.engine, "_compress_impl",
                        lambda messages, **_: used.append(p.engine._config.fresh_tail_count) or messages)
    assert p.engine.should_compress(90_000)
    p.env("LCM_FRESH_TAIL_COUNT=5\n")
    p.engine.compress([{"role": "user", "content": "x"}], force=True)
    assert used == [5]


def test_file_still_being_written_waits(make):
    p = make()
    p.engine.should_compress(1)
    (p.home / ".env").write_text("LCM_FRESH_TAIL_COUNT=5\n")
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 32
    for age in (60, -3600):  # a clock running ahead must not block it
        stamp = time.time() - age
        os.utime(p.home / ".env", (stamp, stamp))
        p.engine.should_compress(1)
        assert p.engine._config.fresh_tail_count == 5
        p.env("LCM_FRESH_TAIL_COUNT=32\n")
        p.engine.should_compress(1)
        (p.home / ".env").write_text("LCM_FRESH_TAIL_COUNT=5\n")


def test_edit_during_the_read_is_not_adopted(make, monkeypatch):
    p = make()
    p.engine.should_compress(1)
    parse = config_reload._parse

    def racing(home, files, unreadable):
        p.env("LCM_FRESH_TAIL_COUNT=6\n")
        return parse(home, files, unreadable)

    p.env("LCM_FRESH_TAIL_COUNT=5\n")
    monkeypatch.setattr(config_reload, "_parse", racing)
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 32
    monkeypatch.setattr(config_reload, "_parse", parse)
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 6


def test_read_failure_never_reaches_the_turn(make, monkeypatch):
    p = make()
    p.engine.should_compress(1)
    for target in ("_read_files", "_home_config"):
        with monkeypatch.context() as m:
            m.setattr(config_reload, target, lambda *_: 1 / 0)
            p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 32


def test_running_compaction_is_visible_in_status(make, monkeypatch):
    p = make()
    seen = []
    monkeypatch.setattr(p.engine, "_compress_impl", lambda messages, **_: seen.append(
        p.engine.get_status()["config_reload"]["held_by_compaction"]) or messages)
    p.engine.compress([{"role": "user", "content": "x"}])
    assert seen == [True]
    assert not p.engine.get_status()["config_reload"]["held_by_compaction"]


def test_helpers_and_child_compressor_follow_the_edit(make):
    class Child:
        _config_threshold_percent = 0.8
        summary_model = "old"
        _summary_model_fallen_back = True
        _previous_summary = "kept"

    p = make()
    p.engine.should_compress(1)
    p.engine._host_fallback_compressor = child = Child()
    p.yaml("lcm:\n  context_threshold: 0.6\n")
    p.env("LCM_SUMMARY_MODEL=new\nLCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD=9\nLCM_SUMMARY_SPEND_MAX_CALLS=77\n"
          "LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS=71\nLCM_SUMMARY_SPEND_WINDOW_SECONDS=72\n"
          "LCM_SUMMARY_SPEND_BACKOFF_SECONDS=73\n")
    p.engine.should_compress(1)
    assert p.engine._host_fallback_compressor is child
    assert (child._config_threshold_percent, child.summary_model) == (0.6, "new")
    assert (child._summary_model_fallen_back, child._previous_summary) == (False, "kept")
    assert p.engine._summary_circuit_breaker.failure_threshold == 9
    assert p.engine._summary_circuit_breaker.cooldown_seconds == 71
    guard = p.engine._summary_spend_guard
    assert (guard.max_calls, guard.window_seconds, guard.backoff_seconds) == (77, 72, 73)
    assert p.engine.summary_model == "new"


def test_same_threshold_from_another_source_is_rederived(make):
    p = make()
    p.engine.should_compress(1)
    before = p.engine._context_threshold_source
    p.env("LCM_CONTEXT_THRESHOLD=0.8\n")
    p.engine.should_compress(1)
    assert p.engine._context_threshold_source != before


def test_window_set_by_the_host_survives_a_reload(make):
    p = make()
    p.engine.should_compress(1)
    p.engine.context_length = 50_000
    p.yaml("lcm:\n  context_threshold: 0.6\n")
    p.engine.should_compress(1)
    assert (p.engine.context_length, p.engine.threshold_tokens) == (50_000, 30_000)


@pytest.mark.parametrize("line", ["OPENAI_API_KEY = sk-secret", "my-api.key=sk-secret", "'K'=sk-secret", "sk-secret"])
def test_instructions_never_swallow_other_lines(make, line):
    p = make()
    p.env(f'LCM_CUSTOM_INSTRUCTIONS="be brief\n{line}\n# note"\n')
    p.engine.should_compress(1)
    assert p.engine._config.custom_instructions == ""
    assert "one line" in p.engine.get_status()["config_reload"]["error"]


def test_escaped_line_breaks_in_instructions_work(make):
    p = make()
    p.env('LCM_CUSTOM_INSTRUCTIONS="one\\ntwo"\n')
    p.engine.should_compress(1)
    assert p.engine._config.custom_instructions == "one\ntwo"


@pytest.mark.parametrize("name", [
    "LCM_SUMMARY_MODEL", "LCM_EXPANSION_MODEL", "LCM_SUMMARY_FALLBACK_MODELS", "LCM_CUSTOM_INSTRUCTIONS",
    "LCM_DATABASE_PATH",
])
def test_missing_line_break_between_settings_is_refused(make, caplog, name):
    caplog.set_level("DEBUG")
    p = make()
    p.env(f"{name}=gpt-5OPENAI_API_KEY=sk-secret\n")
    p.engine.should_compress(1)
    status = p.engine.get_status()
    assert name in status["config_reload"]["error"]
    assert "sk-secret" not in caplog.text + repr(status) + repr(vars(p.engine._config))


@pytest.mark.parametrize("value", ["gpt-5key=sk-secret", "gpt-5 sk-secret", "a/b,gpt-5 sk-secret"])
def test_model_names_hold_only_model_names(make, value):
    p = make()
    p.env(f"LCM_SUMMARY_FALLBACK_MODELS={value}\n")
    p.engine.should_compress(1)
    assert p.engine._config.summary_fallback_models == []
    assert p.engine.get_status()["config_reload"]["error"]
    p.env("LCM_SUMMARY_FALLBACK_MODELS=a/b, c/d\n")
    p.engine.should_compress(1)
    assert p.engine._config.summary_fallback_models == ["a/b", "c/d"]


@pytest.mark.parametrize("text", ["LCM_FRESH_TAIL_COUNT='12\n", "\ufeffLCM_FRESH_TAIL_COUNT='12\n",
                                  "LCM_FRESH_TAIL_COUNT=12\nLCM_FRESH_TAIL_COUNT='13\n"])
@pytest.mark.parametrize("managed", [True, False])
def test_unreadable_line_keeps_the_running_value(make, monkeypatch, tmp_path, managed, text):
    folder = tmp_path / "managed"
    folder.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(folder))
    _write(folder / ".env", "OTHER=1\n")
    p = make()
    target = folder / ".env" if managed else p.home / ".env"
    _write(target, "LCM_FRESH_TAIL_COUNT=11\n")
    p.engine.should_compress(1)
    _write(target, text)
    p.engine.should_compress(1)
    assert p.engine._config.fresh_tail_count == 11
    assert p.engine.get_status()["config_reload"]["error"]


def test_values_hermes_put_into_the_process_are_not_deployment_values(make, monkeypatch):
    from hermes_cli import env_loader

    monkeypatch.setattr(env_loader, "environ_before_dotenv_all", lambda: {"LCM_SUMMARY_MODEL": "launch/private"})
    assert make().engine._config.summary_model == ""
    monkeypatch.setattr(config_reload, "_exec_environ", lambda: None)  # not Linux
    assert make("b").engine._config.summary_model == "launch/private"


def test_unreadable_file_at_startup_does_not_discard_the_other(make, tmp_path):
    home = tmp_path / "x"
    (home / "config.yaml").mkdir(parents=True)
    _write(home / ".env", "LCM_DATABASE_PATH=/mine.db\n")
    assert config_reload.load_home_config(str(home)).database_path == "/mine.db"
    assert "config.yaml" in config_reload._home_config(str(home)).error
    (home / "config.yaml").rmdir()
    _write(home / "config.yaml", "lcm:\n  context_threshold: 0.6\n")
    assert config_reload.load_home_config(str(home)).context_threshold == 0.6
    assert not config_reload._home_config(str(home)).error


def test_huge_number_is_one_invalid_setting(make, tmp_path):
    home = tmp_path / "x"
    home.mkdir()
    _write(home / ".env", f"LCM_FRESH_TAIL_COUNT={'9' * 400}\n")
    _write(home / "config.yaml", "lcm:\n  context_threshold: 0.6\n")
    loaded = config_reload.load_home_config(str(home))
    assert (loaded.fresh_tail_count, loaded.context_threshold) == (32, 0.6)


def test_blank_setting_means_unset(make):
    p = make()
    p.env("LCM_LEAF_CHUNK_TOKENS=\nLCM_DYNAMIC_LEAF_CHUNK_ENABLED=\n")
    p.yaml("lcm:\n  context_threshold: 0.5\n")
    p.engine.should_compress(1)
    assert p.engine.threshold_tokens == 50_000
    assert p.engine._config.leaf_chunk_tokens == LCMConfig().leaf_chunk_tokens


def test_every_refused_edit_is_logged(make, caplog):
    p = make()
    p.engine.should_compress(1)
    _delete(p, ".env")
    for count, threshold in enumerate(("0.8", "0.7", "0.6"), 1):
        p.yaml(f"lcm:\n  context_threshold: {threshold}\n")
        p.engine.should_compress(1)
        p.engine.should_compress(1)
        assert caplog.text.count("no edit is applied") == count
    p.env("# nothing\n")
    p.engine.should_compress(1)
    assert p.engine.threshold_tokens == 60_000


def test_zero_threshold_is_refused(make):
    p = make()
    p.yaml("lcm:\n  context_threshold: 0\n")
    p.engine.should_compress(1)
    assert p.engine.threshold_tokens == 80_000


def test_other_spellings_of_a_home_share_its_settings(make, tmp_path):
    p = make()
    p.engine.should_compress(1)
    p.yaml("lcm: [unclosed\n")
    (tmp_path / "link").symlink_to(p.home)
    for spelling in (f"{p.home}/", str(tmp_path / "link")):
        assert config_reload.load_home_config(spelling).context_threshold == 0.8


def test_engines_do_not_share_mutable_settings(make):
    p = make()
    p.env("LCM_SUMMARY_FALLBACK_MODELS=x/one\n")
    one, two = p.engine.clone_for_agent(), p.engine.clone_for_agent()
    one._config.summary_fallback_models.append("mine")
    config_reload.load_home_config(str(p.home)).summary_fallback_models.append("mine")
    assert two._config.summary_fallback_models == ["x/one"]
    assert config_reload.load_home_config(str(p.home)).summary_fallback_models == ["x/one"]


def test_registered_plugin_reloads_and_shows_it_in_lcm_status(make, monkeypatch):
    import importlib
    import importlib.util
    import json
    import sys

    root = Path(config_reload.__file__).parent
    name = "hermes_lcm_reload_register"
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py", submodule_search_locations=[str(root)])
    plugin = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, plugin)
    spec.loader.exec_module(plugin)
    home = make().home
    p_env = "LCM_FRESH_TAIL_COUNT=7\n"
    _write(home / ".env", p_env)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("LCM_FRESH_TAIL_COUNT", "99")  # another profile's, published by the host

    class Ctx:
        def register_context_engine(self, engine):
            self.engine = engine

    ctx = Ctx()
    plugin.register(ctx)
    lcm_status = importlib.import_module(f"{name}.tools").lcm_status
    assert ctx.engine._config.fresh_tail_count == 7
    _write(home / ".env", "LCM_FRESH_TAIL_COUNT=8\n")
    agent = ctx.engine.clone_for_agent()
    agent.on_session_start("s", hermes_home=str(home))
    agent.should_compress(1)
    assert agent._config.fresh_tail_count == 8
    assert '"config_reload": {"enabled": true' in json.dumps(json.loads(lcm_status({}, engine=agent)))


def test_manually_built_engine_never_reads_files(tmp_path):
    engine = LCMEngine(config=LCMConfig(fresh_tail_count=3), hermes_home=str(tmp_path))
    _write(tmp_path / ".env", "LCM_FRESH_TAIL_COUNT=9\n")
    engine.should_compress(1)
    assert engine._config.fresh_tail_count == 3
