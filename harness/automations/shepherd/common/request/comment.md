# The form of Shepherd's comments

The dashboard already shows what runs, what ran and what came of it, so a comment need not repeat it. These are
the forms for three cases, in English. Use the headings exactly as they are: the dashboard finds the first and the last by them and points the person
to the comment.

## A person has to decide

The notice on the dashboard goes away when a person answers with `/shepherd`. List earlier questions that are still open again in the new
comment.

```markdown
## Decision needed: <what has to be decided, in one sentence>

**Recommendation**: <which option, and the main reason>

| Option | Expected result | Cost |
| --- | --- | --- |
| <option> | <result> | <cost> |

**Evidence**: <the facts that decide it, with links to the runs>

**Until you answer**: <what goes on, and what waits>

Answer: `/shepherd <an answer that can be copied as it is>`
```

Leave out the table when there is only one option.

## A person should know something, and nothing waits for an answer

For a limit of the request, for example. The dashboard does not show it as something to do. When a decision is needed too, write only
that comment and say this in it.

```markdown
## For your information: <what the person should know, in one sentence>

**Evidence**: <the facts that decide it, with links to the runs>

**What happens next**: <what Shepherd goes on with>
```

## The request ends

```markdown
## Request finished: <the conclusion in one sentence, with whether the goal was reached>

| | Goal | Measured |
| --- | --- | --- |
| <metric> | <goal> | <measured> |

**What was achieved**: <the changes that were kept, and the link to the pull request>

**What was not**: <what is missing and why; leave it out when nothing is>

**What you can do**: <for example, review and merge the pull request; leave it out when there is nothing>
```

Answer a person's question directly, without these forms. The scenario may ask for more in the conclusion.
