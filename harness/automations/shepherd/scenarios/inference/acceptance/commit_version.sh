#!/bin/bash
# Commit what a target of a run decided to keep to the request's branch, and print its record with the commit.
# usage: commit_version.sh <branch> <target>
# The change is results/files/<target>/commit.patch. The job that wrote it may have run an agent's code, so only its paths
# are trusted after the check below. The change is committed on the version it was measured on, and merged when the
# branch moved meanwhile: the record names the measured commit. Never forces, and repeating it changes nothing.
set -euo pipefail

branch=$1 result=results/$2.json patch=results/files/$2/commit.patch
mark="Shepherd-Run: $GITHUB_RUN_ID $2"
checkout=$(mktemp -d)/version
version=$(jq -er .version prepared/state.json)
export GIT_AUTHOR_NAME="AKLR shepherd" GIT_AUTHOR_EMAIL=shepherd@users.noreply.github.com
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL

git fetch --quiet origin
tip=$(git rev-parse --quiet --verify "origin/$branch") || tip=$version
git worktree add --quiet --detach "$checkout" "$version"
commit=$(git log -1 --format=%H --grep="^$mark\$" "$version..$tip")
if [[ -z $commit && -s $patch ]]; then
  git -C "$checkout" apply --index "$PWD/$patch"
  # The workflows run with the repository's permissions.
  if git -C "$checkout" diff --cached --name-only --no-renames | grep -E '^\.github/' >&2; then
    echo "The change touches the workflows" >&2
    exit 1
  fi
  git -C "$checkout" commit --quiet -m "$(jq -er .details.summary "$result")" -m "$mark"
fi
commit=${commit:-$(git -C "$checkout" rev-parse HEAD)}
# Every new op appends its Point to this list. Of those that were added at once all are kept, each in one piece.
attributes=$(mktemp)
echo 'tests/plugins/*/cases.py merge=union' > "$attributes"
git -C "$checkout" -c core.attributesFile="$attributes" -c merge.conflictStyle=diff3 \
  merge --quiet --no-edit "$tip" >&2
git -C "$checkout" push --quiet origin "HEAD:refs/heads/$branch"
jq --arg commit "$commit" '.details + {commit: $commit}' "$result"
