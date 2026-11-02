#!/usr/bin/env bash
# Go live for Larmor: fast-forward phone/live to <branch>, then remove that branch's worktree.
# Never pushes, never deletes the branch, never restarts voice (restart it by hand).
#
#   scripts/go-live.sh <branch>
#
# The main checkout must be on phone/live and clean. The worktree under ../larmor-worktrees/<branch> is removed
# only when the branch is an ancestor of phone/live afterwards. Untracked symlinks are forced past. Any other
# untracked or modified file keeps the worktree, and the output says so.
set -euo pipefail

MAIN="${LARMOR_MAIN:-$HOME/Development/SideProjects/larmor}"
LIVE=phone/live

die() { echo "go-live: $*" >&2; exit 1; }

# cleanup_landed_worktree <repo> <worktrees-dir> <branch> <landed-into-ref>
cleanup_landed_worktree() {
  local repo="$1" root="$2" branch="$3" into="$4" wt="" line cur dirt p out
  cur=""
  while IFS= read -r line; do
    case "$line" in
      "worktree "*) cur="${line#worktree }" ;;
      "branch refs/heads/$branch") wt="$cur" ;;
    esac
  done < <(git -C "$repo" worktree list --porcelain)
  [ -n "$wt" ] || return 0
  root="$(cd "$root" 2>/dev/null && pwd -P)" || return 0
  case "$wt" in "$root"/*) ;; *) return 0 ;; esac
  if ! git -C "$repo" merge-base --is-ancestor "$branch" "$into"; then
    echo "go-live: worktree $wt kept: $branch is not an ancestor of $into"
    return 0
  fi
  if ! out="$(git -C "$wt" status --porcelain --ignored --untracked-files=all 2>&1)"; then
    echo "go-live: worktree $wt kept: git status failed there"
    return 0
  fi
  dirt=""
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    p="${line:3}"
    case "${line:0:2}" in "??" | "!!") [ -L "$wt/${p%/}" ] && continue ;; esac
    dirt="$dirt
  $line"
  done <<EOS
$out
EOS
  if [ -n "$dirt" ]; then
    echo "go-live: worktree $wt kept: it has changes besides untracked or ignored symlinks:$dirt"
    return 0
  fi
  if git -C "$repo" worktree remove --force "$wt" 2>/dev/null; then
    echo "go-live: removed worktree $wt"
  else
    echo "go-live: worktree $wt kept: git could not remove it"
  fi
  return 0
}


[ $# -eq 1 ] || { echo "usage: scripts/go-live.sh <branch>" >&2; exit 2; }
BRANCH="$1"
git -C "$MAIN" rev-parse -q --verify "refs/heads/$BRANCH" >/dev/null || die "no local branch $BRANCH"
[ "$(git -C "$MAIN" symbolic-ref -q --short HEAD || true)" = "$LIVE" ] || die "main checkout $MAIN is not on $LIVE"
[ -z "$(git -C "$MAIN" status --porcelain --untracked-files=no)" ] || die "main checkout has uncommitted changes"
PREV="$(git -C "$MAIN" rev-parse --short HEAD)"
git -C "$MAIN" merge -q --ff-only "$BRANCH" || die "$BRANCH does not fast-forward $LIVE ($PREV). Rebase it onto $LIVE first."
echo "go-live: $LIVE $PREV -> $(git -C "$MAIN" rev-parse --short HEAD). Restart voice by hand to pick it up."
cleanup_landed_worktree "$MAIN" "$MAIN-worktrees" "$BRANCH" "$LIVE"
