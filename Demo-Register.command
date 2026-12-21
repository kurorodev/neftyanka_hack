#!/bin/zsh
set -eu
cd "${0:A:h}"
.env314/bin/python -B -u track1.py --station S095 --align S094 S097 --out Track1-Registered --ifc-python .venv/bin/python
open Track1-Registered.html
