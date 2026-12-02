"""Exercise due checks, patches, archiving and migration through the public CLI."""

import json
import os
import pwd
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "automations/shepherd/skills/optimize-and-deliver-kernels/scripts/state.py"
)
CONFIG = """
mode: run
execution: {}
policy:
  max_parallel_campaigns: 2
campaign:
  max_model_usd: 250
budget:
  total_model_usd: 500
  total_node_hours: 48
"""


def call(root, *args, env=None):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--root", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def success(root, *args, env=None):
    result = call(root, *args, env=env)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def began(root):
    """What the last due check that started a run recorded."""
    path = root / "run.json"
    return json.loads(path.read_text()) if path.exists() else None


def wake(root, delta):
    value = json.loads((root / "state.json").read_text())
    value["state"]["wake_at"] = (datetime.now(timezone.utc) + delta).isoformat()
    (root / "state.json").write_text(json.dumps(value))


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "state"
    success(path, "init")
    return path


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "configuration.yaml"
    path.write_text(CONFIG)
    return path


class Run:
    """One workflow run as the foreman makes it: the gate's due check, then saves at the ledger's revision."""

    def __init__(self, root, config, tmp_path, now=True, observation=None):
        self.root, self.config, self.tmp_path = root, config, tmp_path
        options = [*(["--now"] if now else []), *(["--observation", observation] if observation else [])]
        self.started = success(root, "due", "--config", str(config), *options)
        self.due = self.started.get("due")

    def save(self, patch, revision=None):
        source = self.tmp_path / "next.json"
        source.write_text(json.dumps(patch))
        revision = success(self.root, "show")["revision"] if revision is None else revision
        return call(
            self.root,
            "save",
            "--config",
            str(self.config),
            "--revision",
            str(revision),
            "--patch",
            str(source),
        )

    def saves(self, patch):
        return self.save(patch).returncode == 0

    def refuses(self, patch, why):
        """The save fails, for the reason named."""
        result = self.save(patch)
        return result.returncode != 0 and why in result.stderr


BOUNDS = {"model_usd": 200, "deadline": "2100-01-01T00:00:00+00:00"}


def campaign(id_="c1", phase="admitted", model_usd=200, gpu=0, **fields):
    bounds = {**BOUNDS, "model_usd": model_usd}
    return {"id": id_, "phase": phase, "pool": "p1", "gpu": gpu, "bounds": bounds, **fields}


def pool(id_="p1", node_hours=24, **fields):
    """A started pool: it has its end."""
    return {"id": id_, "bounds": {"node_hours": node_hours}, "end": "2100-01-02T00:00:00+00:00", **fields}


def admit(*campaigns):
    """A patch that admits the campaigns onto the started pool."""
    return {"campaigns": by_id(*campaigns), "pools": by_id(pool())}


def by_id(*entries):
    """Entries as a patch addresses them: each under its id."""
    return {entry["id"]: entry for entry in entries}


def state(root):
    return success(root, "show")["state"]


def test_root_expands_environment_variables_and_needs_no_user(tmp_path, monkeypatch, config):
    monkeypatch.setenv("SHEPHERD_TEST_DIR", str(tmp_path))
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "SHEPHERD_TEST_DIR": str(tmp_path)}
    success("$SHEPHERD_TEST_DIR/$USER/state", "init", env=env)
    name = pwd.getpwuid(os.getuid()).pw_name
    assert (tmp_path / name / "state" / "state.json").is_file()
    assert success("$SHEPHERD_TEST_DIR/$USER/state", "due", "--config", str(config), env=env)["due"]


def test_init_creates_missing_private_parents(tmp_path):
    success(tmp_path / "user" / "shepherd" / "state", "init")
    assert (tmp_path / "user" / "shepherd").stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("mode", [0o777, 0o770])
def test_root_under_a_shared_directory_is_refused(tmp_path, mode):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(mode)
    result = call(shared / "state", "init")
    assert result.returncode != 0
    assert "writable" in result.stderr
    assert not (shared / "state").exists()


def test_init_makes_every_new_parent_private_whatever_the_umask(tmp_path):
    root = tmp_path / "a" / "b" / "state"
    result = subprocess.run(
        ["bash", "-c", f'umask 000; exec "{sys.executable}" -I "{SCRIPT}" --root "{root}" init'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for path in (tmp_path / "a", tmp_path / "a" / "b", root):
        assert path.stat().st_mode & 0o777 == 0o700, path


def test_save_rejects_stale_revisions_and_invalid_input(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.save({}, revision=0).returncode == 0
    assert current.save({}, revision=0).returncode != 0
    before = (root / "state.json").read_bytes()
    for content in ("{broken", "[]", '{"bad": NaN}'):
        (tmp_path / "next.json").write_text(content)
        result = call(
            root, "save", "--config", str(config), "--revision", "1", "--patch", str(tmp_path / "next.json")
        )
        assert result.returncode != 0, content
    assert (root / "state.json").read_bytes() == before


def test_an_id_is_one_remote_gpu_takes_as_a_task_name(root, config, tmp_path):
    # worker.md starts each step as `remote-gpu bg --name <campaign>-<step>`, which takes [A-Za-z0-9_-].
    current = Run(root, config, tmp_path)
    assert current.refuses(admit(campaign("bmm.20261116")), "must be letters")
    assert current.saves(admit(campaign("bmm_n128-20261116")))


def test_missing_or_corrupt_state_never_becomes_an_empty_ledger(root, config, tmp_path):
    missing = tmp_path / "missing"
    assert call(missing, "due", "--config", str(config)).returncode != 0
    assert not missing.exists()
    assert call(root, "init").returncode != 0
    (root / "state.json").write_text("{broken")
    assert call(root, "due", "--config", str(config)).returncode != 0
    assert call(root, "init").returncode != 0
    assert began(root) is None


@pytest.mark.parametrize("kind", ["campaigns", "pools"])
def test_save_never_drops_a_budgeted_entry_or_changes_its_bounds(root, config, tmp_path, kind):
    current = Run(root, config, tmp_path)
    entry = campaign() if kind == "campaigns" else pool()
    assert current.save({"pools": by_id(pool()), kind: by_id(entry)}).returncode == 0
    for bad in (
        {kind: {entry["id"]: None}},
        {kind: None},
        {kind: [entry]},
        {kind: {entry["id"]: {"bounds": {key: 1 for key in entry["bounds"]}}}},
        {kind: {entry["id"]: {"bounds": None}}},
        {kind: {"x": {"phase": "admitted"}}},
        {kind: {"../x": entry}},
    ):
        assert current.save(bad).returncode != 0, bad
    assert state(root)[kind] == [entry]


def test_a_patch_merges_into_the_state_and_null_removes_a_key(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.save({**admit(campaign(evidence={"head": "a", "base": "b"})), "note": 1}).returncode == 0
    patch = {"campaigns": {"c1": {"evidence": {"head": None, "report": "r"}}}, "note": None, "wake_at": "t"}
    assert current.save(patch).returncode == 0
    assert state(root) == {
        "campaigns": [campaign(evidence={"base": "b", "report": "r"})],
        "pools": [pool()],
        "last_main_sha": None,
        "wake_at": "t",
    }


def test_an_operation_saves_its_intent_before_its_result_and_stays(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    done = {"operations": {"loop": {"intent_at": "t", "result": "ok"}}}
    assert current.save({"campaigns": by_id(campaign(**done))}).returncode != 0
    assert current.save(admit(campaign(operations={"loop": {"intent_at": "t"}}))).returncode == 0
    assert current.save({"campaigns": {"c1": {"operations": {"loop": None}}}}).returncode != 0
    assert current.save({"campaigns": {"c1": {"operations": [{"id": "loop"}]}}}).returncode != 0
    assert current.save({"campaigns": {"c1": done}}).returncode == 0
    assert current.save({"pools": by_id(pool(**done))}).returncode != 0


def test_a_finished_entry_moves_to_its_archive(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    full = campaign(schema_path="s.json", evidence={"head": "a"}, operations={"loop": {"intent_at": "t"}})
    assert current.save({"campaigns": by_id(full), "pools": by_id(pool(requests=["r"]))}).returncode == 0
    ending = {"phase": "ended", "outcome": "stopped", "settled_model_usd": 0}
    patch = {"campaigns": {"c1": ending}, "pools": {"p1": {"settled_node_hours": 3}}}
    assert current.save(patch).returncode == 0
    kept = state(root)
    assert kept["campaigns"] == [
        {
            "id": "c1",
            "bounds": BOUNDS,
            "schema_path": "s.json",
            **ending,
            "archive": "runs/c1/campaign.json",
        }
    ]
    assert json.loads((root / "runs/c1/campaign.json").read_text()) == {**full, **ending}
    settled = {"id": "p1", "bounds": {"node_hours": 24}, "settled_node_hours": 3}
    assert kept["pools"] == [{**settled, "archive": "runs/p1/pool.json"}]
    # A settled pool has left the ledger, so nothing more is placed on it.
    assert current.refuses({"campaigns": by_id(campaign("c2", gpu=1))}, "while a campaign holds")
    assert json.loads((root / "runs/p1/pool.json").read_text())["requests"] == ["r"]
    # A finished entry still counts in the budget and takes later notes, such as a lifted cooldown.
    assert current.save({"campaigns": {"c1": {"cooldown_until": "t"}}}).returncode == 0
    assert current.refuses({"campaigns": {"c1": {"bounds": {"model_usd": 1}}}}, "changes its admitted bounds")
    # Only the helper names the archive: a patch that dropped the path would write the short form over it.
    for archive in (None, "runs/c1/other.json"):
        assert current.refuses({"campaigns": {"c1": {"archive": archive}}}, "archive is set by the helper")
    assert current.refuses(
        {"campaigns": by_id(campaign("c2", gpu=1, archive="x"))}, "archive is set by the helper"
    )
    assert json.loads((root / "runs/c1/campaign.json").read_text()) == {**full, **ending}


def old_ledger(root, campaigns, pools=()):
    """A schema 1 ledger as the earlier helper left it, and its text."""
    text = json.dumps({"revision": 7, "state": {"campaigns": campaigns, "pools": list(pools)}})
    (root / "state.json").write_text(text)
    return text


def test_a_due_check_migrates_a_schema_1_ledger_and_keeps_it(root, config, tmp_path):
    loop = {"id": "loop", "intent_at": "t", "result": "ok"}
    before = old_ledger(
        root,
        [
            campaign("c1", phase="delivered", settled={"model_usd": 200}, operations=[loop, loop]),
            campaign("c2", phase="no_gain", gpu=1, settled={"model_usd": 0}, outcome={"reason": "r"}),
            campaign("c3", phase="pr_open", gpu=2, settled={"model_usd": 200}, operations=[loop]),
            campaign("c4", phase="stopped", gpu=3, settled={"model_usd": 0}, outcome="owner stop"),
        ],
        [pool(settled_node_hours=5, operations=[{"id": "alloc", "result": "ok"}])],
    )
    current = Run(root, config, tmp_path)
    shown = success(root, "show")
    assert (shown["schema"], shown["revision"]) == (2, 8)
    first, second, third, fourth = shown["state"]["campaigns"]
    assert (first["phase"], first["outcome"], first["settled_model_usd"]) == ("ended", "delivered", 200)
    assert (second["phase"], second["outcome"], second["settled_model_usd"]) == ("ended", "no_gain", 0)
    assert (fourth["phase"], fourth["outcome"]) == ("ended", "owner stop")
    # Nothing an old record held is lost: a repeated operation id, a detailed outcome, a pool's operations.
    assert json.loads((root / "runs/c1/campaign.json").read_text())["operations"] == {
        "loop": loop,
        "loop#1": loop,
    }
    assert json.loads((root / "runs/c2/campaign.json").read_text())["outcome_detail"] == {"reason": "r"}
    assert json.loads((root / "runs/p1/pool.json").read_text())["operations"] == {
        "alloc": {"id": "alloc", "result": "ok"}
    }
    assert third["phase"] == "pr_open" and third["operations"] == {"loop": loop}
    assert shown["state"]["pools"][0]["archive"] == "runs/p1/pool.json"
    assert json.loads((root / "schema-1/state.json").read_text()) == json.loads(before)
    # The migrated ledger takes saves, and the next due check does not migrate again.
    assert current.saves({"campaigns": {"c3": {"phase": "ended", "outcome": "closed"}}})
    Run(root, config, tmp_path)
    assert success(root, "show")["revision"] == 9
    (root / "state.json").write_text(json.dumps({**shown, "schema": 3}))
    assert "newer" in call(root, "due", "--config", str(config)).stderr


@pytest.mark.parametrize(
    "bad, why",
    [
        # Still on its GPU: ending it would free the slot and drop its operations without cleanup.
        (campaign(phase="stopping"), "unknown phase"),
        (campaign(phase="pr_open"), "settled exactly when it leaves its GPU"),
    ],
)
def test_a_schema_1_ledger_that_breaks_a_rule_is_left_alone(root, config, bad, why):
    before = old_ledger(root, [bad])
    result = call(root, "due", "--config", str(config))
    assert result.returncode != 0 and why in result.stderr
    assert (root / "state.json").read_text() == before
    assert not (root / "schema-1").exists() and began(root) is None


def test_phases_only_move_forward_and_leave_the_gpu_after_cleanup(root, config, tmp_path):
    current = Run(root, config, tmp_path)

    def move(phase, **fields):
        return current.save(admit(campaign(phase=phase, **fields)))

    assert "first be saved as admitted" in move("optimizing").stderr
    assert move("admitted").returncode == 0
    assert move("optimizing").returncode == 0
    assert "cannot move back" in move("preparing").stderr
    assert "unknown phase" in move("done").stderr
    # Skipping ahead may not skip the cleanup: every way off the GPU goes through `cleaning`.
    for bad in ("ended", "pr_open", "ready_to_deliver"):
        assert "clean it up first" in move(bad, settled_model_usd=200).stderr, bad
    assert move("cleaning").returncode == 0
    assert move("ready_to_deliver", settled_model_usd=200).returncode == 0
    assert move("ended", settled_model_usd=200).returncode == 0
    assert "has ended" in move("pr_open", settled_model_usd=200).stderr


def test_a_campaign_is_settled_once_and_only_as_it_leaves_its_gpu(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    why = "settled exactly when it leaves its GPU"
    # Settled at 0 it would count as nothing against the budget while it can still spend.
    assert current.refuses({"campaigns": by_id(campaign(settled_model_usd=0))}, why)
    assert current.saves(admit(campaign()))
    assert current.saves({"campaigns": {"c1": {"phase": "optimizing"}}})
    assert current.refuses({"campaigns": {"c1": {"settled_model_usd": 0}}}, why)
    assert current.saves({"campaigns": {"c1": {"phase": "cleaning"}}})
    assert current.refuses({"campaigns": {"c1": {"phase": "ready_to_deliver"}}}, why)
    for between in (100, True):
        patch = {"campaigns": {"c1": {"phase": "ready_to_deliver", "settled_model_usd": between}}}
        assert current.refuses(patch, "never in between"), between
    assert current.saves({"campaigns": {"c1": {"phase": "ready_to_deliver", "settled_model_usd": 200}}})
    assert current.refuses({"campaigns": {"c1": {"settled_model_usd": 0}}}, "settled once")
    assert current.refuses({"campaigns": {"c1": {"settled_model_usd": None}}}, why)


def test_a_pool_is_settled_once_after_its_campaigns_left_it(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    # Settled as it is created, it would leave the ledger for its archive with its allocation still live.
    assert current.refuses(
        {"pools": by_id(pool(settled_node_hours=0))}, "later save than the one that creates it"
    )
    assert current.saves({"pools": by_id(pool()), "campaigns": by_id(campaign())})
    assert current.refuses({"pools": {"p1": {"settled_node_hours": 3}}}, "while a campaign holds")
    assert current.saves({"campaigns": {"c1": {"phase": "ended", "settled_model_usd": 0}}})
    for bad in (-1000, "3", True):
        assert current.refuses({"pools": {"p1": {"settled_node_hours": bad}}}, "non-negative number"), bad
    assert current.saves({"pools": {"p1": {"settled_node_hours": 3}}})
    # Neither lowered nor removed: a removed amount could be settled again, lower.
    for again in (0, None):
        assert current.refuses({"pools": {"p1": {"settled_node_hours": again}}}, "settled once"), again
    assert state(root)["pools"][0]["settled_node_hours"] == 3


def test_gpus_and_budget_are_capped(root, config, tmp_path):
    current = Run(root, config, tmp_path)

    def patch(*campaigns, pools=None):
        return {"campaigns": by_id(*campaigns), "pools": by_id(*(pools or [pool()]))}

    assert current.refuses(patch(campaign(model_usd=251)), "exceeds campaign.max_model_usd")
    for same in (0, "0"):
        assert current.refuses(patch(campaign("c1"), campaign("c2", gpu=same)), "hold the same GPU"), same
    assert current.refuses(patch(campaign("c1"), campaign("c2", gpu=None)), "records its pool and gpu")
    two = (campaign("c1"), campaign("c2", gpu=1))
    assert current.refuses(patch(*two, pools=[pool(node_hours=49)]), "exceed budget.total_node_hours")
    assert current.saves(patch(*two, pools=[pool()]))
    assert current.refuses(patch(campaign("c3", gpu=2, model_usd=50)), "max_parallel_campaigns")
    # c1 ends having spent its 200, so its GPU is free but c2's 200 and a third 250 are over the 500.
    assert current.saves({"campaigns": {"c1": {"phase": "ended", "settled_model_usd": 200}}})
    assert current.refuses(patch(campaign("c3", gpu=0, model_usd=250)), "exceed budget.total_model_usd")
    assert current.saves(patch(campaign("c3", gpu=0, model_usd=100)))


def test_lowering_a_cap_blocks_admissions_and_nothing_else(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves({"campaigns": by_id(campaign("c1"), campaign("c2", gpu=1)), "pools": by_id(pool())})
    lowered = CONFIG
    for cap, low in (
        ("total_model_usd: 500", 100),
        ("max_model_usd: 250", 120),
        ("max_parallel_campaigns: 2", 1),
    ):
        lowered = lowered.replace(cap, f"{cap.split(':')[0]}: {low}")
    config.write_text(lowered)
    assert current.saves({"wake_at": "t"})
    assert current.saves({"campaigns": {"c1": {"phase": "cleaning"}}})
    # Ending one campaign does not make room for another above the lowered cap.
    swap = {"c1": {"phase": "ended", "settled_model_usd": 200}, **by_id(campaign("c3", model_usd=1))}
    assert current.refuses({"campaigns": swap}, "max_parallel_campaigns")
    assert current.saves({"campaigns": {"c1": {"phase": "ended", "settled_model_usd": 200}}})
    assert current.refuses(
        {"campaigns": by_id(campaign("c3", model_usd=121))}, "exceeds campaign.max_model_usd"
    )
    assert current.refuses({"campaigns": by_id(campaign("c3", model_usd=1))}, "max_parallel_campaigns")
    assert current.saves({"campaigns": {"c2": {"phase": "ended", "settled_model_usd": 0}}})
    assert current.refuses({"campaigns": by_id(campaign("c3", model_usd=1))}, "exceed budget.total_model_usd")
    # A pool settles at what it used, even above its bound and the cap.
    assert current.saves({"pools": {"p1": {"settled_node_hours": 60}}})
    # A migration is held to the lowered caps no more than a save is.
    shown = success(root, "show")
    (root / "state.json").write_text(json.dumps({"revision": shown["revision"], "state": shown["state"]}))
    assert Run(root, config, tmp_path).due


def test_a_campaign_is_placed_only_on_a_started_pool_that_outlives_it(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    why = "started, unsettled pool"
    assert current.refuses({"campaigns": by_id(campaign())}, why)
    late = {"model_usd": 200, "deadline": "2100-01-03T00:00:00+00:00"}
    for bad in (campaign(bounds={"model_usd": 200}), campaign(bounds=late), campaign(pool="p2")):
        assert current.refuses({"campaigns": by_id(bad), "pools": by_id(pool())}, why), bad
    # Requested, not started: its end is not known yet.
    requested = {"id": "p1", "bounds": {"node_hours": 24}}
    assert current.refuses({"campaigns": by_id(campaign()), "pools": by_id(requested)}, why)
    assert current.saves(admit(campaign()))
    # Only the save that places it is held to this.
    assert current.saves({"campaigns": {"c1": {"phase": "optimizing"}}, "pools": {"p1": {"end": None}}})


def test_only_run_and_drain_save_and_drain_admits_nothing(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves(admit(campaign()))
    text = CONFIG
    config.write_text(text.replace("mode: run", "mode: drain"))
    assert current.refuses(admit(campaign("c2", gpu=1)), "drain admits no campaign")
    assert current.saves({"campaigns": {"c1": {"phase": "cleaning"}}})
    for mode in ("mode: observe", ""):
        config.write_text(text.replace("mode: run", mode))
        assert current.refuses({"note": 1}, "mode run or drain"), mode


def test_an_unset_cap_blocks_admissions_by_name_and_nothing_else(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves(admit(campaign()))
    config.write_text(CONFIG.replace("total_model_usd: 500", "total_model_usd: null"))
    assert current.refuses(admit(campaign("c2", gpu=1)), "budget.total_model_usd is not set")
    assert current.saves({"campaigns": {"c1": {"phase": "cleaning"}}})


def test_a_due_check_takes_the_state_directory_from_the_configuration(root, config):
    config.write_text(CONFIG.replace("execution: {}", f"execution: {{state_dir: {root}}}"))
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "due", "--config", str(config)], capture_output=True, text=True
    )
    assert json.loads(result.stdout)["due"], result.stderr
    assert (
        "--root is required"
        in subprocess.run([sys.executable, "-I", str(SCRIPT), "show"], capture_output=True, text=True).stderr
    )


def test_concurrent_saves_at_one_revision_keep_one(root, config, tmp_path):
    # Two runs that both read revision 0: the ledger takes one patch and the other reads again.
    Run(root, config, tmp_path)
    (tmp_path / "next.json").write_text("{}")
    save = ("save", "--config", str(config), "--revision", "0", "--patch", str(tmp_path / "next.json"))
    with ThreadPoolExecutor(4) as pool_:
        codes = list(pool_.map(lambda _: call(root, *save).returncode, range(4)))
    assert codes.count(0) == 1
    assert success(root, "show")["revision"] == 1


def test_a_run_waits_for_wake_at_unless_something_changed(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves({"wake_at": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()})
    assert "waiting_until" in success(root, "due", "--config", str(config))
    # A check that waits starts nothing: the wake stays for the next one.
    assert "waiting_until" in success(root, "due", "--config", str(config))
    assert Run(root, config, tmp_path, now=True).due
    wake(root, timedelta(minutes=30))
    config.write_text(CONFIG + "# changed\n")
    assert Run(root, config, tmp_path, now=False).due
    for delta in (timedelta(minutes=-1), timedelta(hours=3)):
        wake(root, delta)
        assert Run(root, config, tmp_path, now=False).due, delta


def test_a_run_cut_off_before_its_last_save_is_followed_at_once(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves({"wake_at": (datetime.now(timezone.utc) + timedelta(minutes=100)).isoformat()})
    # The next run is due by force and is cancelled before it saves: what it started is not recorded as
    # waited on, so the wake it found must not hold the run after it back.
    revision = success(root, "show")["revision"]
    assert Run(root, config, tmp_path, now=True).due
    assert "wake_at" not in state(root)
    assert success(root, "show")["revision"] == revision + 1
    assert Run(root, config, tmp_path, now=False).due
    # Nothing to drop: the check leaves the revision a running agent may hold.
    assert success(root, "show")["revision"] == revision + 1


def test_a_save_that_sets_no_wake_at_leaves_none(root, config, tmp_path):
    current = Run(root, config, tmp_path)
    assert current.saves({"wake_at": (datetime.now(timezone.utc) + timedelta(minutes=100)).isoformat()})
    # It leaves wake_at out because an action could run now; the earlier one must not survive it.
    assert current.saves({"note": 1})
    assert "wake_at" not in state(root)
    assert Run(root, config, tmp_path, now=False).due


def test_a_wake_at_beyond_the_limit_waits_the_limit(root, config, tmp_path):
    # Ignored, it would start a run at every trigger of the longest waits.
    current = Run(root, config, tmp_path)
    assert current.saves({"wake_at": (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()})
    waiting = success(root, "due", "--config", str(config))["waiting_until"]
    assert datetime.fromisoformat(waiting) <= datetime.now(timezone.utc) + timedelta(hours=2)


def test_an_idle_ledger_is_skipped_for_a_day_while_its_observation_holds(root, config, tmp_path):
    current = Run(root, config, tmp_path, observation="seen")
    assert success(root, "show")["run"]["observation"] == "seen"
    assert current.saves(admit(campaign()))
    # Something is still running, so no observation can make the ledger idle.
    assert current.refuses({"idle_observation": "seen"}, "every campaign ended")
    assert current.saves({"campaigns": {"c1": {"phase": "ended", "settled_model_usd": 0}}})
    assert current.saves({"pools": {"p1": {"settled_node_hours": 1}}})
    # GitHub may have moved since the run began: only what it began with is known to be covered.
    assert current.refuses({"idle_observation": "later"}, "the observation this run began with")
    far = (datetime.now(timezone.utc) + timedelta(hours=20)).isoformat()
    assert current.saves({"idle_observation": "seen", "wake_at": far})
    due = ("due", "--config", str(config))
    assert "waiting_until" in success(root, *due, "--observation", "seen")
    # What the skip waited on moved: the wake is over the two hours any other wait gets.
    assert Run(root, config, tmp_path, now=False, observation="moved").due
    assert "idle_observation" not in state(root)
    assert Run(root, config, tmp_path, observation="seen").saves({"idle_observation": "seen", "wake_at": far})
    assert Run(root, config, tmp_path, now=False).due
    # A run that began without an observation cannot make the ledger idle.
    assert current.refuses({"idle_observation": "seen"}, "the observation this run began with")
