#!/bin/zsh
set -eu
cd "${0:A:h}"
if curl --silent --fail --max-time 2 http://127.0.0.1:8765/status | grep -q '"app":"ScanBIM"'; then
    open 'http://127.0.0.1:8765/?import=1'
else
    exec .env314/bin/python -B -u app.py --open
fi
