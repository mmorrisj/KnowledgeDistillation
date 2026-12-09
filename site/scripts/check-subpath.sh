#!/usr/bin/env bash
# Build the site for a sub-path, as the GitHub Pages preview does, and fail if any
# link or asset still points at the root of the domain. Run from the site folder.
set -euo pipefail

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

SITE_BASE=/preview PUBLIC_STATIC_PREVIEW=true npx astro build --outDir "$out/preview" >/dev/null

escaped="$(grep -rhoE '(href|src)="/[^"]*"' "$out/preview" --include='*.html' | grep -v '="/preview/' | sort -u || true)"
if [ -n "$escaped" ]; then
  echo "These links ignore the base path. Build them with pagePath() from src/lib/paths.ts:"
  echo "$escaped"
  exit 1
fi
echo "Sub-path build: every link and asset stays under the base path."
