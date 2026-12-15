#!/usr/bin/env bash
# Checks a PR before it can drive semantic-release (see .github/workflows/pr-title.yml).
# Inputs (env): TITLE, BODY, LABELS (JSON array of label names), REPO, NUMBER, GH_TOKEN.
# Set COMMITS_FILE to read the commits ('<sha> <message>', NUL-separated) from a
# file instead of the GitHub API; the tests use it.
set -euo pipefail

LABEL=breaking-change
types='build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test'
title_re="^($types)(\([^()]+\))?!?: [^[:space:]]"
# Close to the parser's header pattern; scope and \w differ only in edge cases.
breaking_header_re='^[[:alnum:]_]*(\([^)]*\))?!: '
# Same note keywords as conventional-commits-parser (conventionalcommits preset).
# The parser matches them case-insensitively, so every grep below uses -i.
breaking_note_re='^[[:space:]|*]*BREAKING[ -]CHANGE[:[:space:]]'
# GitHub's Revert button titles PRs 'Revert "<original title>"'.
revert_re='^Revert "'
# The PR commits API returns at most this many commits.
max_commits=250

# Print user input on one log line: the runner also splits lines on a bare
# '\r', which would let a title start a workflow command.
oneline() { local s=${1//[$'\r\n']/ }; printf '%s' "$s"; }

# Look for a BREAKING CHANGE note. A here-string, not a pipe into 'grep -q':
# with pipefail, grep exiting early can SIGPIPE the writer and hide a match.
has_note() { grep -Eiq "$breaking_note_re" <<<"${1//$'\r'/}"; }

errors=0
printf 'Title: %s\n' "$(oneline "$TITLE")"

if ! [[ $TITLE =~ $title_re || $TITLE =~ $revert_re ]]; then
  echo "::error title=PR title::The title is not a conventional commit. Use '<type>[(scope)][!]: <description>' with type one of: ${types//|/, }."
  errors=1
fi

# GitHub reads these markers anywhere in the pushed commit message, and a
# squash merge writes the PR title and body into it.
skip_re='\[(skip ci|ci skip|no ci|skip actions|actions skip)\]'
if [[ $TITLE =~ $skip_re ]] || [[ ${BODY:-} =~ $skip_re ]]; then
  echo "::warning title=Skip CI::The title or body has a skip-CI marker: once squash-merged, the tests, the Docker build and the release do not run for this commit on the target branch."
fi

reasons=()
[[ $TITLE =~ $breaking_header_re ]] && reasons+=("the title has '!'")
if has_note "${BODY:-}"; then
  reasons+=("the PR body has a BREAKING CHANGE note")
fi

commits=$(mktemp)
if [[ -n ${COMMITS_FILE:-} ]]; then
  cp "$COMMITS_FILE" "$commits"
else
  gh api --paginate "repos/$REPO/pulls/$NUMBER/commits" \
    --jq '.[] | .sha[:7] + " " + .commit.message + "\u0000"' >"$commits"
fi
count=0
while IFS= read -r -d '' msg; do
  msg=${msg#$'\n'}  # gh ends each record with a newline
  [[ -z $msg ]] && continue
  count=$((count + 1))
  header=${msg%%$'\n'*}
  body=
  [[ $msg == *$'\n'* ]] && body=${msg#*$'\n'}
  if [[ ${header#* } =~ $breaking_header_re ]] || has_note "$body"; then
    reasons+=("commit '$(oneline "$header")' is breaking")
  fi
done <"$commits"

if ((count >= max_commits)); then
  echo "::error title=Too many commits::The PR has $max_commits or more commits and the API does not list them all, so they cannot all be checked for breaking markers. Split it into smaller PRs."
  errors=1
fi

has_label=$(jq -r --arg l "$LABEL" 'index($l) != null' <<<"${LABELS:-[]}")

if ((${#reasons[@]})); then
  printf 'Breaking marker: %s\n' "${reasons[@]}"
  if [[ $has_label == true ]]; then
    echo "::warning title=Major release::This PR is marked breaking and labelled '$LABEL': merging it to main releases a new MAJOR version."
  else
    echo "::error title=Major release::This PR is breaking (see the log) and would release a new MAJOR version. If that is intended, add the '$LABEL' label. If not, remove the '!' and any BREAKING CHANGE note from the title, body and commits (squash merge only uses the title and body)."
    errors=1
  fi
elif [[ $has_label == true ]]; then
  echo "::warning title=Major release::The PR has the '$LABEL' label but no '!' or BREAKING CHANGE note: no major version will be released."
fi

exit "$errors"
