# Pull request maintenance

The playbook of the workflow `maintain-pull-requests`: it maintains one open stack upgrade pull request of
aklr-shepherd[bot] into `main`, once, at the head a script bound, and answers the member's comment that asked
for the run. The workflow's prompt names the pull request, the bound head and the bound comment, and has the
agent read this page from the starting `main` checkout before it switches branches.

This page has no front matter, is not compiled and fills nothing in: what the run needs of gh-aw (its gate, the
check of the bound head before any write, the safe outputs and their limits) is declared in
`harness/automations/shepherd/workflows/maintain-pull-requests.md`. A pull request is never routed here by an issue's agent.

## The run

`fortnightly-stack-upgrade` owns this pull request's automatic `ci` follow-up: repairing a red run after
it completes, writing the green run's evidence, making the pull request ready and the green notification.
This run handles the pull request as it is now, once. It does not make the pull request ready, post a green
notification or wait for CI. It repairs a failed check only when the bound comment asks to fix CI failures;
otherwise it reports pending or red checks and ends.

## The request

With no bound comment, or one whose text is only `@aklr-shepherd`, maintain the whole pull request as this
page says. Otherwise do what the comment asks and only that, within this page's rules:

- A question, a judgment or an analysis, such as whether a suggestion is sound: answer it with one
  `add_comment`, with the evidence, and write nothing else. Never push, update the body, reply in or resolve a
  thread for it, and never widen it into a whole pass, whatever earlier comments ask.
- Work on part of the pull request, such as the latest review: handle that part as below and leave the rest.
- Fixing CI failures: take the bound head's failed runs, the `ci` run in `status.json` or one that
  `actions_list` `list_workflow_runs` gives for the head branch with `head_sha` equal to the bound head. Read
  their failures with `actions_get` and `get_job_logs`, and fix what `babysit-pr` and `root-cause-fix` verify
  from that evidence.
- What these rules forbid: say so in the answer and do the rest.

End a request with text by answering it in `add_comment`, unless a reply in a thread already answers it.

## What you read

Use GitHub's `pull_request_read` tool for the pull request:

- `get` for the title, body, head branch and head SHA. End with `noop` when the head SHA is not the bound head.
- `get_reviews`, `get_comments` and `get_review_comments`, with every page. When a comment is bound, exactly
  one comment's `id` from `get_comments` must equal it; with none or several, call `report_incomplete` and
  write nothing else.

`get_review_comments` returns `review_threads`, `totalCount` and `pageInfo`. Keep reading until
`pageInfo.hasNextPage` is false and the number of threads read equals `totalCount`. For each thread, its
comments must number its `total_count`. When either history is incomplete, call `report_incomplete` and
write nothing else. A thread's `id` is the `thread_id` for resolving it. The numeric comment ID for a reply is
the number after `#discussion_r` in the thread's first comment `html_url`.

The gateway may filter feedback from unapproved authors and add a `[Filtered]` notice. With any such notice,
treat the history as partial. If it hides the bound comment or other input you need, or the thread counts above
are incomplete, call `report_incomplete`, say that filtered feedback left the history incomplete, and write
nothing else. Otherwise state the limited coverage in the answer that does not depend on a push, or in the
run summary or `noop` when there is no such answer. Never claim that all feedback was covered.

Under `/tmp/gh-aw/agent/maintenance/`, `status.json` holds the bound head's `ci` run and GPU jobs,
`green`, `conflict`, `behind`, `draft` and `reviewers`.

The checkout is `main` with all history and the `upgrade-stack/*` branches. `git checkout -q -f <branch>`
follows the pull request's head; check that `git rev-parse HEAD` is the bound head before you change
anything. `gh` has no token here, `git push` has no credentials, and no GPU is here. A command has ten
minutes; start a longer one in the background.
Before a push, run the `upgrade-stack` skill's Checks Before a Push, and push only when all of it passes.

`git status` can show files under `harness/` whose mode alone changed: the runner restored that folder without
its executable bits. They are not yours. Stage what you changed by path, never everything.

## How you write

Each write is one safe-output call. Write the call's JSON object to a file and give it on stdin, for example
`safeoutputs reply_to_pull_request_review_comment . < /tmp/gh-aw/agent/reply-1.json`. Each call returns an
`output_id`; keep it for the calls that depend on it.

| What | Safe output | Give it |
|---|---|---|
| Append your commits | `push_to_pull_request_branch` | `branch` and `message`. At most one. It appends and cannot force-push |
| Rewrite the body when a claim changed | `update_pull_request` | `body`, all of it |
| Answer a review thread | `reply_to_pull_request_review_comment` | `comment_id` and `body` |
| Resolve a fixed review thread | `resolve_pull_request_review_thread` | `thread_id` |
| Answer the conversation or report low-risk findings | `add_comment` | `body` |

When this run pushes, call `push_to_pull_request_branch` first. Put its `output_id` in `depends-on` for every
reply about that fix, for `update_pull_request`, and for any `add_comment` that reports the fix. Resolve only
a thread whose finding that push fixes, and put the reply's `output_id` in the resolve call's `depends-on`.
Use at most two `add_comment` calls: one that depends on the push for fix reports, and one with no dependency for
answers and findings that do not depend on it.
For a finding you do not fix, reply with the command and output that show why, do not make that reply depend
on a push, and do not resolve the thread.

gh-aw runs dependent writes only after their prerequisites succeed. A failed, skipped or cancelled push stops
the reply, body update and resolve that depend on it. The push's activation comment and workflow summary give
the real commit link. Never write a commit SHA of your own.

In a whole pass, answer every unresolved thread of medium or higher risk, Copilot's included, and each review or conversation
comment that asks something of this pull request: the fix, or the command that shows the finding is wrong and
its output. Low-risk findings go in one conversation answer. A run with nothing to write ends with `noop` and one
line that says why.

A push may change only `aklr/plugins/**`, `tests/plugins/**`, `docs/**`, `README.md` and `stack.json`: one that changes any
other file is refused whole, with every other change in it, and so is one that changes a file under a top-level
folder whose name starts with a dot, an `AGENTS.md` or a `CONTRIBUTING.md`. What the pull request needs
elsewhere is handed to a person in an answer. No commit trailer and no line in a body credits a model or a tool.

## Never

- Merge, approve, enable auto-merge, force-push, rebase a pushed commit, or open another pull request.
- Make the pull request ready for review, or post a green notification.
- Edit anything under `aklr/core/` or `aklr/evaluation/`. When the work needs it, stop before editing and say which files,
  what change and why there is no way around it, in an answer.
- Change a file under `.github/`.
- Say a check passed that is pending, cancelled or did not run.
- Read, print or ask for a key or a secret's value.
