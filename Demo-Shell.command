#!/bin/zsh
set -eu
cd "${0:A:h}"
.env314/bin/python -B -u track1.py --station S450 --out Track1-S450 --ifc-python .venv/bin/python
open Track1-S450.html
