# Delivery

Requires `allow_draft_pr`, current evidence, a frozen commit and confirmed cleanup.

Re-fetch main. If freshness from the validation base is stale (see [validation](validation.md)), or the
head does not merge cleanly into main (in a scratch worktree of main, `git merge --no-commit --no-ff
<head>` exits non-zero; remove the worktree after), mark evidence stale and hand the candidate to the
owner. Otherwise write the PR as `harness/skills/open-pr/SKILL.md` says (title, body, evidence), on a
local branch named with `branch_prefix` whose head is the validated commit, and ask for it with the
`create_pull_request` safe output, as a draft. Nothing is pushed from the run: the workflow applies the
safe output after the run returns, and re-creates the commits, so the PR's head has the validated
commit's tree and another SHA. Its evidence comes from the validated commit merged into the validation
base, which open-pr allows, and the body says so, with the validation base and the main the last
freshness check passed on. For a regime candidate the body states
the crossover and the workloads on each side.

- Save the PR-create intent with the validated commit's tree before asking. Put a campaign marker
  (`shepherd-campaign: <id>`) in the body and search the PRs for it, closed ones included, before
  asking: a marker that is found means reconcile, never a second PR. The next run finds the PR by its
  marker and saves the result; a PR whose head tree is not the saved one is evidence overturned. A PR
  still missing in the run after the one that asked is `unknown`: read that workflow run's safe-output
  log before asking again.
- A campaign with an `issue` says `Refs #<issue>` in the body, never a closing keyword: the request may
  have other PRs. Save `pr_url` and a one-line `summary` (the measured result) in the campaign.
- Add `publication.ci_gpu_label` (`ci:gpu` when unset) once, with the `add_labels` safe output, only with
  `allow_ci_gpu_label`; never `ci:priority-high`. Comment, with `add_comment`, only with
  `allow_pr_comments`, deduplicated by content hash; a comment is the only way shepherd tells an open
  PR's readers something.
- What needs the owner goes to `publication.attention_issue`, when set, the same way: intent first,
  deduplicated by content hash. It needs no `allow_pr_comments`: naming the issue authorizes it.
