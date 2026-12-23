#!/bin/zsh
set -eu
exec "${0:A:h}/Start-ScanBIM.command" --drawings
