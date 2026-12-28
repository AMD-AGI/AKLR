# What the scenarios share

All dynamic scenarios share one loop. A person asks on an issue, Shepherd decides and dispatches Workers, each Worker
leaves its result in its run, and its end starts Shepherd's next round, which continues the same session. Workers are Shepherd's background tasks: a round
dispatches everything that can start and never waits for a single one.

This directory holds only what the scenarios have in common and gh-aw and GitHub Actions cannot do. How a scenario does its
work is up to the scenario. Nothing here names one.

## A scenario

Everything of a scenario lies in `scenarios/<scenario>/`:

| Part | Says |
| --- | --- |
| Playbook, `<playbook>.md` | How Shepherd splits the work, judges results and ends the request |
| Worker, `<worker>.yml` | Machines, images, permissions and secrets |
| `<name>_target.py` | One unit of work: the fields that the playbook defines, and their checks |
| `<name>_scenario.py` | How targets are checked, carried out and reported |

`Scenario` in `scenario.py` is the only class with methods to override. It must be given `title`, `target_type` and
`run_target`. `max_targets`, `check_plan`, `group_targets`, `run_targets`, `report_columns` and `report_details`
have defaults.

```python
@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleScenario(Scenario[ExampleTarget]):
    title = "Example report"
    target_type = ExampleTarget

    def run_target(self, target):
        ProgressReporter().stage(target.id, "measuring", {"Model": target.model})
        throughput = measure(target.model)
        return Result(
            target=target, outcome=Outcome.SUCCESS, reason="measured", details={"throughput": throughput}
        )


if __name__ == "__main__":
    sys.exit(ExampleScenario().main())
```

The three jobs of the Worker run this module, each with its command:

```text
plan      Target.validate, check_plan, group_targets     before a GPU is taken
run       run_targets, run_target for each target        on the machine
report    report_columns, report_details                 also when the run was stopped
```

## The files

| File | For | Why gh-aw or Actions cannot do it |
| --- | --- | --- |
| `target.py`, `result.py`, `scenario.py` | What goes into a Worker and what comes out | Actions knows only whether a job succeeded |
| `reporter.py` | The only entry for progress: `stage`, with the scenario's own columns. Also `save_checkpoint` and `load_checkpoint`, for a scenario that can continue its work | gh-aw does not see inside a Worker's script |
| `progress/` | `publisher.cjs` uploads progress while the script runs, `snapshots.py` reads it, `facts.py` and `dashboard.py` show it on the issue, `evidence.py` collects it for Shepherd, with what its earlier rounds left in `handoff/` | Only the JavaScript SDK can upload while a step runs. Actions cannot select artifacts by version |
| `dispatch.py` | The rules for starting a Worker, the next round of Shepherd and the session it continues, and `/shepherd stop` | `concurrency` only queues, `skip-if-match` searches only issues and pull requests, `engine.durable` does not know which session belongs to an issue, and no output cancels a run |
| `worker_run.py` | What GitHub knows of one Worker run | |
| `github.py` | The API of one repository, and Markdown for comments | |
| `comment.md` | The forms of a comment of Shepherd: a decision that it needs, information, and the end of a request | |
| `actions/` | The steps that every Worker's `plan` and `finish` job share | |

Work Queue was tried with gh-aw v1.4.8. Its compiler refuses a Worker that is no gh-aw workflow, and a dispatcher that also
has a Ledger. A failed task never releases the tasks that depend on it, so nothing would start Shepherd.

## The dashboard

Each request has one comment that shows how it stands. Three parts can be changed without each other:

| Part | Says |
| --- | --- |
| `progress/facts.py` | What GitHub knows of the request, without any Markdown: every target with its reason, state, progress and result, and what Shepherd asked |
| `progress/dashboard.py` | The default template `Dashboard`, one method for each part, and the update of the comment |
| `scenarios/<scenario>/dashboard.py`, only where a scenario wants to look different | A subclass that overrides the parts that differ |

```python
class ExampleDashboard(Dashboard):
    def headline(self):
        return f"## Throughput {self.targets[0].details['throughput']}"


TEMPLATE = ExampleDashboard
```

The template is that of the first Worker whose scenario has one. Text that an agent or a script wrote goes through `as_text` or
`as_code` of `github.py`.

## The rules for dispatching

A Worker may start on a target unless

1. another run works on it,
2. it failed 3 times in a row since a person last wrote, or its last run was cancelled on GitHub's page or by a time limit, or
3. a person stopped the request with `/shepherd stop`, or closed the issue. Both also cancel the running Workers.

A run with a repair of the automation counts only the failures with the same commit of it.

The end of a Worker run starts a round of Shepherd unless one is running. The end of that one starts the next if a Worker ended or a
person wrote meanwhile. Every run end also checks earlier runs for missed events, and the schedule every 6 hours is only a fallback.
Runs that a person dispatched on an issue that Shepherd never worked on start none.

A target keeps its `id`. A later run finds its last checkpoint and earlier results by it. Nothing else is recorded: how
things stand is read from GitHub's runs and their artifacts each time.

`scenarios/release/` and `scenarios/stack_upgrade/` are fixed processes that Actions drives without Shepherd. They need no
playbook, target or `Scenario`, and use only `github.py` and `fortnight.py`, the calendar they share.
