#!/bin/sh
set -eu
cd "$(dirname "$0")"
trap 'code=$?; if [ "$code" -ne 0 ]; then echo "Startup stopped. Check the message above or open Results.html."; if [ -t 0 ]; then printf "Press Return to close."; read -r reply || true; fi; fi' EXIT
cd project
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.10/bin"
echo "Outreach | Preparing the local dashboard…"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
if ! command -v uv >/dev/null 2>&1 && command -v python3.10 >/dev/null 2>&1; then
    python3.10 launcher.py
else
    uv=$(command -v uv || true)
    if [ -z "$uv" ]; then
        uv="$PWD/.runtime/uv"
        if [ ! -x "$uv" ]; then
            case "$(uname -m)" in
              arm64) arch=aarch64; sha=fd5de59c5e2bb987ee79ecfc4176973a0ad0befa8a8833e2dbf09a17678a6c21 ;;
              x86_64) arch=x86_64; sha=75e3ab5a3697d6dcc63c1a164d22e1737b7f3d14f81ee0a139eae6727f95def5 ;;
              *) echo "Unsupported Mac processor."; exit 1 ;;
            esac
            echo "First run requires internet. Downloading the Python installer (uv)…"
            mkdir -p .runtime
            name="uv-$arch-apple-darwin"
            curl -fL --retry 2 --connect-timeout 15 --max-time 180 "https://github.com/astral-sh/uv/releases/download/0.13.15/$name.tar.gz" -o .runtime/uv.tgz
            printf '%s  %s\n' "$sha" .runtime/uv.tgz | shasum -a 256 -c -
            tar -xzf .runtime/uv.tgz -C .runtime --strip-components=1 "$name/uv"
        fi
    fi
    echo "Loading Outreach. The first run can take a few minutes."
    "$uv" run --no-project --python 3.10 --with-requirements requirements.txt python launcher.py
fi
