#!/bin/zsh
set -eu
if [[ $# -gt 0 ]]; then input="${1:A}"; fi
cd "${0:A:h}"
out="Track1-S008"
if [[ $# -gt 0 ]]; then
    out="Track1-import"
    .env314/bin/python -B -u track1.py --cloud "$input" --units m --out "$out" --ifc-python .venv/bin/python
else
    .env314/bin/python -B -u track1.py --station S008 --out "$out" --ifc-python .venv/bin/python
fi
open "$out.html"
