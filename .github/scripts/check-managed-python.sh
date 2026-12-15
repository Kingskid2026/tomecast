#!/bin/sh
# Checks that Tomecast, installed by install.sh, runs on a Python that uv installed itself, not
# on the distro's: a distro upgrade can remove the distro's Python, and Tomecast with it.
set -eu
# The uv install.sh used: the one on PATH, or the one it installed.
uv="$(command -v uv || echo "$HOME/.local/bin/uv")"
python="$(readlink -f "$("$uv" tool dir)/tomecast/bin/python")"
managed="$(readlink -f "$("$uv" python dir)")"
case "$python" in
    "$managed"/*) echo "Tomecast runs on uv's own Python: $python ($("$python" --version))" ;;
    *)
        echo "Tomecast runs on $python, not on a Python that uv installed (in $managed)" >&2
        exit 1
        ;;
esac
