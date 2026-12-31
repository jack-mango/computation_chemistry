#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_html="$repo_root/Problem Set 3/HF_V1_DESIGN.html"

pandoc \
  "$repo_root/Problem Set 3/HF_V1_DESIGN.md" \
  --from=markdown \
  --to=html5 \
  --standalone \
  --mathml \
  --toc \
  --toc-depth=3 \
  --highlight-style=pygments \
  --metadata pagetitle="hf_v1 software design" \
  --template="$repo_root/scripts/templates/design_document.html" \
  --output="$output_html"

printf 'Wrote %s\n' "$output_html"
