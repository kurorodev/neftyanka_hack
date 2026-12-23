#!/bin/zsh
set -eu
cd "${0:A:h}"
if curl --silent --fail --max-time 2 http://127.0.0.1:8765/status | grep -q '"app":"ScanBIM"'; then
    open 'http://127.0.0.1:8765/?import=1'
    exit 0
fi
for interpreter in .venv/bin/python build/venv/bin/python .env314/bin/python; do
    if [[ -x "$interpreter" ]] && "$interpreter" -B -c 'import torch, ezdxf, ifcopenshell, pypdfium2, PIL' 2>/dev/null; then
        exec "$interpreter" -B -u app.py --open
    fi
done
echo 'Сначала установите зависимости рабочей станции по README.md.'
exit 1
