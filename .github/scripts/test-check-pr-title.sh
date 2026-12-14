#!/usr/bin/env bash
# Tests for check-pr-title.sh. Run: .github/scripts/test-check-pr-title.sh
set -uo pipefail

script="$(dirname "$0")/check-pr-title.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
failed=0

# expect <exit code> <title> <body> <labels JSON> [commit records...]
# Commit records are written the way gh prints them: '<sha> <message>' NUL newline.
expect() {
  local want=$1 title=$2 body=$3 labels=$4
  shift 4
  : >"$tmp/commits"
  local c
  for c in "$@"; do printf '%s\0\n' "$c" >>"$tmp/commits"; done
  TITLE=$title BODY=$body LABELS=$labels COMMITS_FILE="$tmp/commits" \
    bash "$script" >"$tmp/out" 2>&1
  local got=$?
  if [[ $got != "$want" ]]; then
    echo "FAIL (want $want, got $got): $title"
    sed 's/^/    /' "$tmp/out"
    failed=1
  else
    echo "ok: $title"
  fi
}

expect 0 'feat: add a thing' '' '[]' 'abc1234 feat: add a thing'
expect 0 'fix(ws): handle close' 'Fixes the close path.' '[]'
expect 0 'fix: quiet logs [skip ci]' '' '[]'
expect 1 'Update stuff' '' '[]'
expect 1 'feat:no space' '' '[]'
expect 1 'feature: wrong type' '' '[]'

# Breaking markers need the label.
expect 1 'feat!: drop protocol 1' '' '[]'
expect 0 'feat!: drop protocol 1' '' '["dependencies","breaking-change"]'
expect 1 'feat(ws)!: drop protocol 1' '' '[]'
expect 1 'fix: x' $'Some text\n\nBREAKING CHANGE: the port moved' '[]'
expect 1 'fix: x' $'Some text\r\n* BREAKING-CHANGE: CRLF body' '[]'
expect 1 'fix: x' '' '[]' 'abc1234 fix: fine' 'def5678 refactor(api)!: rename'
expect 1 'fix: x' '' '[]' $'abc1234 fix: y\n\nBREAKING CHANGE: z'
expect 0 'fix: x' '' '["breaking-change"]' $'abc1234 fix: y\n\nBREAKING-CHANGE: z'

# Not breaking.
expect 0 'fix: x' 'mentions a breaking change in lower case' '[]' \
  $'abc1234 fix: y\n\nnot a BREAKING CHANGE: mid-line' "def5678 Merge branch 'main' into feat"
expect 0 'docs: x' '' '["breaking-change"]'

exit "$failed"
