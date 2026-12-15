# Ordinary task

The shepherd's playbook `ordinary-task`, the fallback route: it does anything a member asks of the
repository that no other playbook does, a question about it, a review, a change to its code, its tests or
its documents, and answers it, with a draft pull request for a change. The shepherd's agent reads this page
when a request is routed here, and follows it for that request. A pass does the whole task, and the shepherd
comes back to the request only when its owner labels the issue `shepherd` again.

The issue's text is the task.

## The pass

You have a shell, the checkout, the GitHub tools to read issues, pull requests and runs, and about 40
minutes.

1. Do what the text asks, as `AGENTS.md` and the skill for that kind of work say (`harness/skills/`). Read
   before you change; test what you changed, as far as the sandbox runs it (`python3 -m pip install pytest
   pyyaml` when they are missing; no GPU is here), and say what you could not run.
2. **A change** is one draft pull request a request. Work on a branch from `main`:
   `git checkout -q -b shepherd/<issue>-<a few words> origin/main`, the words in lowercase letters, digits and
   hyphens (`shepherd/42-fix-env-docs`): a pull request on any other branch is refused. Commit, then request
   `create_pull_request` with that `branch`, its title and body as `harness/skills/open-pr/SKILL.md` says
   for the kinds of the change, with the line `Refs #<issue>`. Never change a file under
   `aklr/core/runtime/` or `.github/`. No commit trailer and no line in the body credits a model or a
   tool. Merging is the owner's.
3. **Answer** with one comment, as "Output format" says. Then the status:

   | Status | When |
   |---|---|
   | `shepherd:done` | the task is finished |
   | `shepherd:needs-diagnose` | you cannot go on: you need an answer first, or the task is more than one pass can do. Write what is missing as a dated line under `## Log` of the request's file, and ask nothing on the issue: `diagnose-stops` starts on the label, and only it asks the owner (`shepherd:needs-owner`) |
   | `shepherd:idle` | nothing is left to do now, and the request stands: its owner labels the issue again for more |

## Output format

Plain text, at most three sentences, no list and no table: what you changed or found; the draft pull request
as `#123` (its title in quotes while it has no number); what you could not do or did not check, if anything.

## Never

- Do a playbook's work here: a request another playbook's row fits goes to that playbook.
