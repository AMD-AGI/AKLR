# Playbook example

The shepherd's playbook `example`: say here in the third person what it does for a request and what it
delivers. The shepherd's agent reads this page when a request is routed here, and follows it for that
request. Then say, in a few sentences, what a pass does and when the shepherd comes back to the request.

An issue playbook is this page and a row of the table in "Route a request" of `harness/automations/shepherd/workflows/shepherd.md`: its name
(this file's), what a request that fits asks, in the words requests use, what does not fit, and this
page's path. It has no front matter and is not compiled. What it needs of gh-aw (a safe output, a tool, a
step that runs before the agent) is declared in `harness/automations/shepherd/workflows/shepherd.md`, which issue playbooks share, as
are the engine, the request's file, the output style and the GPU (`harness/automations/shepherd/workflows/shared/`). This page itself
is a template, never a route.

## Task configuration

The playbook's own configuration, as one `json` block: the script that checks what the agent starts reads
this block, so a limit is written once.

```json
{"limits": {"<value>": {"min": 1, "max": 4, "default": 2}}}
```

What the work runs with is yours to derive from what the request asks and how hard it is, within `limits`.
List each value the playbook sets, and what it is derived from:

| Value | Derive it from |
|---|---|
| `<value>` | what in the request or the target decides it; its range in `limits`; its default, and when to leave it |

What the text states wins over what you derive. Record the values in the request's file, with one line of
why. A value outside a limit is checked and refused outside you, by a script: never by this page alone.

## The pass

The playbook's own steps: do the work, deliver it through the shepherd's safe outputs, write the request's
file (name the sections this playbook keeps there, beside what every request's file has), and say which status the pass ends with: `shepherd:running` while the work goes on,
`shepherd:idle` or `shepherd:done` when it does not. A request you cannot go on with gets a dated line
under `## Log` that says what stopped you, then `shepherd:needs-diagnose`: `diagnose-stops` asks the owner,
never you.

## Output format

The layout of the request's one comment, which every `add_comment` rewrites: the sentence it opens with
(the first one names the playbook), the table's columns if it has one, and what may follow.

## Never

- What this playbook's work must not do, beyond the shepherd's own "Never".
