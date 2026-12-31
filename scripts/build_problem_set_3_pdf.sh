#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_tex="$repo_root/Problem Set 3/molecular_hydrogen_homework.tex"
output_pdf="$repo_root/Problem Set 3/molecular_hydrogen_homework.pdf"
tmpdir="$(mktemp -d)"

cleanup() {
  rm -rf "$tmpdir"
}

trap cleanup EXIT

latexmk \
  -pdf \
  -interaction=nonstopmode \
  -halt-on-error \
  -outdir="$tmpdir" \
  "$source_tex"

cp "$tmpdir/molecular_hydrogen_homework.pdf" "$output_pdf"

printf 'Wrote %s\n' "$output_pdf"
