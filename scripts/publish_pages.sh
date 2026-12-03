#!/usr/bin/env bash
# publish_pages.sh: build the results dashboard as a static site and publish it to the repo's
# gh-pages branch, which GitHub Pages serves (https://<owner>.github.io/<repo>/).
#
# Usage: scripts/publish_pages.sh --db results/<group>.sqlite [--remote origin] [--dry-run]
#
# The site is built from the sweep database, which only exists locally (results/ is gitignored
# and the download needs a W&B key), so GitHub cannot build it; this script builds it here.
# Each build becomes one new commit on gh-pages whose parent is the remote branch's current tip,
# so the push is always a fast-forward (never a force push). The branch holds only the site.
# --dry-run builds and commits locally and prints the commit, but pushes nothing.
#
# Refuses to run when the dashboard code has uncommitted changes, so every published page can
# be traced to the source commit named in its gh-pages commit message.
# bash-target: 3.2+ (macOS) and 5.x. Needs: git, uv.
set -euo pipefail

die() { printf 'publish_pages: %s\n' "$1" >&2; exit "${2:-1}"; }

db="" remote="origin" dry_run=0
while [ $# -gt 0 ]; do
  case "$1" in
    --db) [ $# -ge 2 ] || die "--db needs a path" 2; db="$2"; shift 2 ;;
    --remote) [ $# -ge 2 ] || die "--remote needs a name" 2; remote="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) die "unknown argument: $1 (see --help)" 2 ;;
  esac
done
[ -n "$db" ] || die "--db is required, e.g. --db results/sweep-20261130-130800.sqlite" 2
[ -f "$db" ] || die "no database at $db" 2

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
if [ -n "$(git status --porcelain -- src/resetsweep/results)" ]; then
  die "src/resetsweep/results has uncommitted changes; commit them first so the site matches a commit"
fi
source_commit="$(git rev-parse --short HEAD)"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
site="$work/site"

uv run sweep-results site --db "$db" --out "$site"
touch "$site/.nojekyll"  # serve files as they are; no Jekyll processing

parent=""
if git ls-remote --exit-code --heads "$remote" gh-pages >/dev/null 2>&1; then
  git fetch --quiet "$remote" gh-pages
  parent="$(git rev-parse FETCH_HEAD)"
fi

# Stage the site into a private index so the working tree and the real index are untouched.
export GIT_INDEX_FILE="$work/index"
git --work-tree="$site" add --all .
tree="$(git write-tree)"
unset GIT_INDEX_FILE

if [ -n "$parent" ] && [ "$(git rev-parse "$parent^{tree}")" = "$tree" ]; then
  echo "gh-pages already holds this exact site; nothing to publish"
  exit 0
fi

message="site: dashboard from $(basename "$db") at $source_commit"
if [ -n "$parent" ]; then
  commit="$(git commit-tree "$tree" -p "$parent" -m "$message")"
else
  commit="$(git commit-tree "$tree" -m "$message")"
fi

if [ "$dry_run" -eq 1 ]; then
  echo "dry run: built commit $commit ($message); not pushed"
  exit 0
fi
git push "$remote" "$commit:refs/heads/gh-pages"
echo "published $commit to $remote/gh-pages ($message)"
