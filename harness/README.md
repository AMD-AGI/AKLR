# AKLR Agent Harness

`harness/` is the `aklr` plugin: AKLR's agent skills (`skills/<name>/SKILL.md`, each with the description
that says when to use it), the subagents they start, the scripts they run and those scripts' tests.

## Installation

The repository root holds the plugin's marketplace, in Claude Code's format, which Codex and Cursor also read.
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
