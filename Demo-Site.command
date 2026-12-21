#!/bin/zsh
set -eu
cd "${0:A:h}"
.env314/bin/python -B -u site_tiles.py --site --out Track1-Site --ifc-python .venv/bin/python
.env314/bin/python -B -c 'from pathlib import Path; import webbrowser; webbrowser.open(Path("Track1-Site.html").resolve().as_uri())'
