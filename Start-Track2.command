#!/bin/zsh
set -e
cd "$(dirname "$0")"
for interpreter in .venv-track2/bin/python build/venv/bin/python .venv/bin/python; do
  if [[ -x "$interpreter" ]] && "$interpreter" -c 'import ezdxf, pypdfium2, numpy, scipy, ifcopenshell, PIL' 2>/dev/null; then
    exec "$interpreter" track2.py --open
  fi
done
echo "Сначала установите зависимости по инструкции в TRACK2.md"
exit 1
