#!/usr/bin/env bash
# Prints the id of the pull request run that already validated the tree of a commit on the default
# branch, or nothing. A squash merge of an up-to-date branch gives `main` exactly the tree that
# `merge-ready` was green for minutes earlier, so CI need not run on it a second time.
#
#   GH_TOKEN=... bash scripts/validated-pull-request.sh <owner/repo> <commit>
#
# All of these must hold, else nothing is printed and the caller validates in full:
# - the commit is the merge commit of a pull request and has one parent;
# - the pull request's head contains that parent, so its run tested the head's own tree and not a
#   merge with an older base;
# - the head's tree is the commit's tree;
# - GitHub Actions reported `merge-ready` as successful on that head.
set -euo pipefail
repo=$1
commit=$2

api() { gh api "repos/$repo/$1" --jq "$2"; }

read -r tree parent parents < <(api "commits/$commit" '"\(.commit.tree.sha) \(.parents[0].sha) \(.parents | length)"')
[[ $parents == 1 ]] || exit 0
head=$(api "commits/$commit/pulls" "[.[] | select(.merge_commit_sha == \"$commit\") | .head.sha][0] // empty")
[[ -n $head ]] || exit 0
[[ $(api "commits/$head" .commit.tree.sha) == "$tree" ]] || exit 0
[[ $(api "compare/$parent...$head" .behind_by) == 0 ]] || exit 0
# The job's page is .../actions/runs/<run>/job/<job>.
url=$(api "commits/$head/check-runs?check_name=merge-ready&filter=latest" \
  '[.check_runs[] | select(.app.slug == "github-actions")][0] | select(.conclusion == "success") | .details_url')
[[ $url =~ /actions/runs/([0-9]+)/ ]] && echo "${BASH_REMATCH[1]}"
exit 0
