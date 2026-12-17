# AKLR Agent Harness

This directory is the home of AKLR's agent-facing kernel lifecycle. It defines
how generated kernels enter AKLR, how kernel pull requests are reviewed, and
how releases are qualified for downstream engines.

The initial layout is intentionally small: the skills are usable guidance, and
`scripts` and `tests` hold the scripts they run and those scripts' tests, without CI.

## Lifecycle

1. `monitor-upstreams` identifies a candidate.
2. `port-generated-kernels` integrates it.
3. `review-kernel-pr` validates the pull request.
4. `build-runtime-image` creates a reproducible runtime.
5. `qualify-downstream` checks SGLang, vLLM, and ATOM compatibility.

`open-pr` opens the pull request of any step, with the evidence its kinds need.
`read-validation` reads a validation result, local or from CI, per Point.
`release` writes the notes of a draft GitHub Release of a commit of `main` that a full CI run found green, and says how the latest release is patched; it never approves, tags or publishes.
`upgrade-stack` moves `stack.json` to new SGLang, vLLM and aiter and adapts AKLR to them, in a pull request of its own.
`tdd` is the red-green loop for a change to what code under `aklr/` does, and for any test.
`bad-cases` lists mistakes agents have made in AKLR, checked when reviewing a change or opening a pull request.

The lifecycle is governed by [rules.md](rules.md), [gates.md](gates.md), and
[gate-config.md](gate-config.md).

## Installation

`harness/` is the `aklr` plugin, holding the AKLR skills and subagents. The
repository root holds its marketplace, in Claude Code's format, which Codex and Cursor also read.
Install it separately in each agent you use. Inside an AKLR checkout you need none of this; see
[Inside this repository](#inside-this-repository).

### Claude Code

```text
/plugin marketplace add AMD-AGI/AKLR
/plugin install aklr@amd-aklr
```

Skills run as `/aklr:<skill>`, for example `/aklr:kernel-optimization-book`, and subagents
as `aklr:<name>`. Update with `claude plugin update aklr@amd-aklr`, then `/reload-plugins`.
On a machine without a GitHub SSH key, set `CLAUDE_CODE_PLUGIN_PREFER_HTTPS=1` first.

### Codex

```bash
codex plugin marketplace add AMD-AGI/AKLR --sparse .claude-plugin --sparse harness
codex plugin add aklr@amd-aklr
```

The `--sparse` paths fetch only the plugin instead of the whole repository. Start a new session,
then run skills as `$aklr:<skill>`. Update with `codex plugin marketplace upgrade amd-aklr`. Codex
plugins carry no subagents, so subagents are available only inside an AKLR checkout.

### Inside this repository

Nothing to install. Claude Code, Codex and Cursor load the harness straight from the checkout, so
skill edits take effect right away.

- Claude Code: trust the repository once in an interactive session and start at its root. Skills
  are `/aklr:<skill>`; run `/reload-plugins` after editing one.
- Codex: skills are `$aklr:<skill>`; subagents need the project to be trusted.
- Cursor: skills keep their bare names; there are no subagents.

If you also installed the plugin, Claude Code uses the installed copy (start with
`claude --plugin-dir harness` to use the checkout instead), Codex uses the checkout, and Cursor
shows each skill twice.

## Layout

`.claude-plugin/plugin.json` is the plugin's manifest, and `.claude-plugin/marketplace.json` at the
repository root its marketplace. Claude Code, Codex and Cursor all read Claude Code's format, so
there is one of each.

- `skills/`: every AKLR agent skill, `skills/<name>/SKILL.md`, kept only here.
- `agents/`: subagent definitions the skills start, `agents/<name>.md`. Codex reads only TOML
  from `.codex/agents`, a symlink to `agents/codex/`; each `<name>.toml` there points back to
  `agents/<name>.md`, so the prompt is written once.
- `scripts/`: scripts the skills run, such as `forge_task/`.
- `hooks/`: a Claude Code mod, `register.tsx`: while you hold a `remote-gpu` job, a band above the
  prompt shows your jobs, free nodes per cluster and the tasks Claude started there.
- `tests/`: tests of the scripts.

## Deploy Shepherd

Restrict the `shepherd` environment to `main`. Keep `aklr-shepherd-safe` runners isolated from
PR code and separate from the `aklr-shepherd` agent pool. Install the GitHub App with write access
to Actions, contents, issues and pull requests. Set `SHEPHERD_APP_ID`, `SHEPHERD_ALLOWED_USERS`,
`SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL`. Configure secrets `SHEPHERD_APP_PRIVATE_KEY`,
`SHEPHERD_LLM_API_KEY`, `SHEPHERD_SAFE_API_KEY`, `SHEPHERD_SAFE_KNOWN_HOSTS`,
`SHEPHERD_CHECKPOINT_KEY` (32 bytes in hex) and, for a private CA, `SHEPHERD_SAFE_CA`.

Edit [workflow sources](automations/shepherd/workflows) and run
`harness/automations/shepherd/compile_workflows.sh` with gh-aw v1.2.2. Commit generated locks
with the sources. Label an issue `shepherd` to start.
