#!/bin/zsh
set -eu
cd "${0:A:h}"
for app in build/mac/OsBIM-2.2.0.app build/mac/OsBIM-1.9.0.app build/mac/OsBIM.app "/Applications/OsBIM.app"; do
    if [[ -d "$app" ]]; then
        exec open "$app" --args "$@"
    fi
done
echo 'Сначала соберите приложение по инструкции в macos/README.md.'
exit 1
