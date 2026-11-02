#!/usr/bin/env bash
# Self-test for scripts/go-live.sh in a temp repo. Run: scripts/test-go-live.sh
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/go-live.sh"
T="$(cd "$(mktemp -d)" && pwd -P)"; trap 'rm -rf "$T"' EXIT
R="$T/larmor"; W="$T/larmor-worktrees"
git init -q -b phone/live "$R"; git -C "$R" config user.email t@t; git -C "$R" config user.name t
echo a >"$R/a"; git -C "$R" add a; git -C "$R" commit -qm one
fail() { echo "FAIL: $*"; exit 1; }
mk() { git -C "$R" worktree add -q -b "$1" "$W/$1" phone/live; echo "$1" >"$W/$1/$1.txt"; git -C "$W/$1" add .; git -C "$W/$1" commit -qm "$1"; }
export LARMOR_MAIN="$R"
# landed, with node_modules symlink: ff + removed, branch kept
mk good; ln -s /tmp "$W/good/node_modules"
out="$("$S" good)"; echo "$out" | grep -q "removed worktree $W/good" || fail "good: $out"
[ ! -e "$W/good" ] && [ -f "$R/good.txt" ] && git -C "$R" rev-parse -q --verify refs/heads/good >/dev/null || fail "good state"
# untracked real file: ff happens, worktree kept and reported
mk dirty; echo x >"$W/dirty/stray"
out="$("$S" dirty)"; echo "$out" | grep -q "kept: it has changes" && echo "$out" | grep -q stray || fail "dirty: $out"
[ -e "$W/dirty" ] || fail "dirty removed"
# non-ff refused
git -C "$R" worktree add -q -b old "$W/old" HEAD~1 2>/dev/null || git -C "$R" worktree add -q -b old "$W/old" "$(git -C "$R" rev-list --max-parents=0 HEAD)"
echo q >"$W/old/q"; git -C "$W/old" add .; git -C "$W/old" commit -qm q
"$S" old >/dev/null 2>&1 && fail "non-ff accepted"
# ignored real file refused, showUntrackedFiles=no cannot hide strays, broken git status keeps the worktree
echo '*.pem' >"$R/.gitignore"; git -C "$R" add .gitignore; git -C "$R" commit -qm ign
mk ign; echo k >"$W/ign/a.pem"
out="$("$S" ign)"; echo "$out" | grep -q "a.pem" && [ -e "$W/ign" ] || fail "ignored: $out"
mk hid; echo x >"$W/hid/secret"; git -C "$R" config status.showUntrackedFiles no
out="$("$S" hid)"; git -C "$R" config --unset status.showUntrackedFiles
echo "$out" | grep -q "secret" && [ -e "$W/hid" ] || fail "showUntracked: $out"
mk brk; echo "gitdir: /nonexistent" >"$W/brk/.git"
out="$("$S" brk 2>&1 || true)"; [ -e "$W/brk" ] || fail "broken removed: $out"
# regenerable ignored paths are allowed, .env still blocks
printf '%s\n' node_modules dist build '.venv*' __pycache__ '*.log' .yarn/cache .husky/_ .env >"$R/.gitignore"; git -C "$R" add .gitignore; git -C "$R" commit -qm ign2
mk regen
mkdir -p "$W/regen/node_modules/x" "$W/regen/pkg/node_modules/y" "$W/regen/dist" "$W/regen/.venv-app" "$W/regen/pkg/__pycache__"
for f in node_modules/x/i pkg/node_modules/y/i dist/o .venv-app/p pkg/__pycache__/c run.log; do echo 1 >"$W/regen/$f"; done
out="$("$S" regen)"; echo "$out" | grep -q "removed worktree $W/regen" || fail "regen: $out"
mk envf; mkdir "$W/envf/node_modules"; echo 1 >"$W/envf/node_modules/i"; echo S=1 >"$W/envf/.env"
out="$("$S" envf)"; echo "$out" | grep -q "\.env" && [ -e "$W/envf" ] || fail "env: $out"
echo "go-live self-test: ok"
