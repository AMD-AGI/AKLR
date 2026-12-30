# What the scenarios share

All dynamic scenarios share one loop. A person asks on an issue, Shepherd decides and dispatches Workers, each Worker
leaves its result in its run, and its end starts Shepherd's next round, which continues the same session. Workers are Shepherd's background tasks: a round
dispatches everything that can start and never waits for a single one.

This directory holds only what the scenarios have in common and gh-aw and GitHub Actions cannot do. How a scenario does its
work is up to the scenario. Nothing here names one.

## A scenario

Everything of a scenario lies in `scenarios/<scenario>/`, in the layout of section 5 of [`AGENTS.md`](../AGENTS.md):

| Part | Says |
| --- | --- |
| The scenario's Shepherd, `workflows/<scenario>-orchestrator.md` | How Shepherd splits the work, judges results and ends the request |
| `workflows/<worker>.yml` | Machines, images, permissions and secrets |
| `workers/<worker>/target.py` | One unit of work: the fields that the scenario's Shepherd defines, and their checks |
| `workers/<worker>/worker.py` | How targets are checked, carried out and reported |
| `acceptance/` | What is kept, delivered or released |

`Worker` in `worker/base.py` is the only class with methods to override. It must be given `title`, `target_type` and
`run_target`. `check_plan`, `group_targets`, `run_targets`, `report_columns` and `report_details` have defaults.
A run takes as many targets as it is given.

```python
@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleWorker(Worker[ExampleTarget]):
    title = "Example report"
    target_type = ExampleTarget

    def run_target(self, target):
        ProgressReporter().stage(target.id, "measuring", {"Model": target.model})
        throughput = measure(target.model)
        return Result(
            target=target, outcome=Outcome.SUCCESS, reason="measured", details={"throughput": throughput}
        )


if __name__ == "__main__":
    sys.exit(ExampleWorker().main())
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
| `worker/target.py`, `worker/result.py`, `worker/base.py` | What goes into a Worker and what comes out: the checked plan, the Result of each target, and the report | Actions knows only whether a job succeeded, not which target ended how |
| `worker/reporter.py` | The only entry for progress: `stage`, with the Worker's own columns, and `publish` for files that must not be lost with the machine | gh-aw does not see inside a Worker's script |
| `worker/publisher.cjs` and, in `request/`, `snapshots.py`, `facts.py`, `dashboard.py`, `evidence.py` | The publisher uploads progress while the script runs, `snapshots.py` reads it, `facts.py` and `dashboard.py` show it on the issue, `evidence.py` collects it for Shepherd, with what its earlier rounds left in `handoff/` | Only the JavaScript SDK can upload while a step runs. Actions cannot select artifacts by version |
| `request/dispatch.py` | The rules for starting a Worker, for choosing by the issue's label between the Shepherd of a scenario and the triage, for the next round of a Shepherd and the session it continues, and for `/shepherd stop` | `concurrency` only queues, `skip-if-match` searches only issues and pull requests, `engine.durable` does not know which session belongs to an issue, and no output cancels a run |
| `request/worker_run.py` | What GitHub knows of one Worker run: its issue, targets, plan and refusal | A run of Actions has no field for its issue or its targets |
| `github.py` | The API of one repository, and Markdown for comments | `gh api` repeats no failed read. gh-aw sanitizes only its own outputs, and the dashboard is written without a model |

The steps that every Worker's `plan` and `finish` job share are in `actions/`, the forms of Shepherd's comments in
`common/request/comment.md`.

Work Queue was tried with gh-aw v1.4.8. Its compiler refuses a Worker that is no gh-aw workflow, and a dispatcher that also
has a Ledger. A failed task never releases the tasks that depend on it, so nothing would start Shepherd.

## The dashboard

Each request has one comment that shows how it stands. Three parts can be changed without each other:

| Part | Says |
| --- | --- |
| `request/facts.py` | What GitHub knows of the request, without any Markdown: every target with its reason, state, progress and result, and what Shepherd asked |
| `request/dashboard.py` | The default page `render(facts)`, a function for each of its parts, and the update of the comment |
| `scenarios/<scenario>/dashboard.py`, only where a scenario wants to look different | Its own `render(facts)`, put together from those parts |

```python
def render(facts):
    targets = newest_targets(facts)
    rows = [ended_row(target, LABELS[target.state], reported_columns(target)) for target in targets]
    return fit(
        lambda limit: [
            f"## Throughput {targets[0].details['throughput']}",
            ended_targets("Tasks", rows, limit),
            footer(facts),
        ]
    )
```

The page is that of the first Worker whose scenario has one. Text that an agent or a script wrote goes through `as_text` or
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

A target keeps its `id`. A later run finds its earlier results by it, and its last checkpoint where the Worker saves one. Nothing else is recorded: how
things stand is read from GitHub's runs and their artifacts each time.

The release and the stack upgrade are fixed processes that Actions drives without Shepherd. They need no
Shepherd, target or `Worker`, and use only `github.py` and `fortnight.py`, the calendar they share.
