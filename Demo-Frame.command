#!/bin/zsh
set -eu
cd "${0:A:h}"
.env314/bin/python -B -u track1.py --station S095 --align S094 S097 --steel-context auto --out Track1-Frame --ifc-python .venv/bin/python
.env314/bin/python -B benchmark_steel_gaps.py --embed
.env314/bin/python -B -c 'from pathlib import Path; import webbrowser; webbrowser.open(Path("Track1-Frame.html").resolve().as_uri()+"#gaps")'
