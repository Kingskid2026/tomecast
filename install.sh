#!/bin/sh
# Tomecast installer: https://github.com/Kingskid2026/tomecast
#
#   curl -fsSL https://raw.githubusercontent.com/Kingskid2026/tomecast/main/install.sh | sh
#   wget -qO- https://raw.githubusercontent.com/Kingskid2026/tomecast/main/install.sh | sh
#
# What this does (no sudo, everything stays in your home folder):
#   1. Checks that this system can run Tomecast: Linux with glibc 2.34 or newer.
#   2. Installs uv, the Python tool manager, into ~/.local/bin if you don't have it (or
#      where you've asked for it: UV_INSTALL_DIR, XDG_BIN_HOME or XDG_DATA_HOME/../bin).
#      uv adds that folder to your PATH in your shell's startup file.
#   3. Uses uv to install Tomecast from PyPI, on uv's own copy of Python (it downloads one the
#      first time), never your distro's, so a distro upgrade can't take Python away from it.
#      If pipx or pip installed a `tomecast` command before, this one replaces it.
#   4. Runs `tomecast --version` to check that it worked, and makes sure the `tomecast`
#      command will be on your PATH in new terminals.
#   5. Adds Tomecast to your app launcher (GNOME, KDE, Hyprland launchers and others) and to
#      the "Open with" menu for EPUB files, by writing two small files under ~/.local/share.
#
# Run it again any time to update. Running it again after a distro upgrade is safe, and fixes
# a Tomecast that stopped starting after one.
# Tomecast downloads its voice engines and models later, on first launch, after asking.
set -eu

UV_VERSION="0.13.7"
# PyPI still has two early previews (0.0.1 and 0.0.2) that run on Python 3.11 and need no Qt.
# Without a floor, uv falls back to them where the real thing can't install.
MIN_VERSION="0.2"
# When the installed Tomecast has extras (such as layout), the floor is the first release that
# has them. With 0.2's floor, where an extra's packages can't be installed, uv quietly picks
# 0.2.0 (which has none, so uv only warns) and an update becomes a downgrade. With this one,
# uv stops instead and leaves the install as it was. A new extra raises it to its own release.
EXTRAS_MIN_VERSION="0.3"
# uv's own Python, not the distro's: the newest version the whole of Tomecast (the optional
# layout add-on's ONNX Runtime included) has builds for, and the tests cover.
PYTHON_VERSION="3.14"
# Qt (PySide6) needs it; README.md lists the distros that have it.
MIN_GLIBC="2.34"
# CI points this at a local checkout to test unreleased code. Otherwise it's Tomecast from PyPI,
# with the extras it was installed with (see installed_extras).
PACKAGE="${TOMECAST_PACKAGE:-}"
HELP="https://github.com/Kingskid2026/tomecast#install"

say() { printf 'tomecast-install: %s\n' "$1"; }
fail() {
    printf 'tomecast-install: error: %s\n' "$1" >&2
    exit 1
}

# Whether version $1 (2.28, 0.2.0, 0.3.0rc1, 2.39.9000) is at least $2, by its first two numbers.
at_least() {
    have_major="${1%%.*}" want_major="${2%%.*}"
    have_minor="${1#"$have_major"}" want_minor="${2#"$want_major"}"
    have_minor="${have_minor#.}" want_minor="${want_minor#.}"
    have_minor="${have_minor%%[!0-9]*}" want_minor="${want_minor%%[!0-9]*}"
    case "$have_major.${have_minor:-0}.$want_major.${want_minor:-0}" in
        *[!0-9.]* | *..* | .*) return 1 ;;
    esac
    [ "$have_major" -gt "$want_major" ] ||
        { [ "$have_major" -eq "$want_major" ] && [ "${have_minor:-0}" -ge "${want_minor:-0}" ]; }
}

[ "$(uname -s)" = "Linux" ] || fail "Tomecast only supports Linux."

# glibc's ldd ends its first line with the version ("ldd (GNU libc) 2.39"); musl's says "musl".
libc="$(ldd --version 2>&1 | head -n 1)" || true
case "$libc" in
    *musl*) fail "Tomecast doesn't support musl systems such as Alpine yet. See $HELP" ;;
esac
glibc="${libc##* }"
case "$glibc" in
    [0-9]*.[0-9]*)
        at_least "$glibc" "$MIN_GLIBC" ||
            fail "Tomecast needs glibc $MIN_GLIBC or newer (this system has $glibc). See $HELP"
        ;;
esac

download() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$1"
    else
        fail "this installer needs curl or wget. Install one with your package manager and try again."
    fi
}

# Where uv's installer put uv: in the first of these folders that is set (its --help lists
# them; UV_UNMANAGED_INSTALL and CARGO_DIST_FORCE_INSTALL_DIR are other names for the first).
installed_uv() {
    for dir in "${UV_INSTALL_DIR:-}" "${CARGO_DIST_FORCE_INSTALL_DIR:-}" \
        "${UV_UNMANAGED_INSTALL:-}" "${XDG_BIN_HOME:-}" "${XDG_DATA_HOME:+$XDG_DATA_HOME/../bin}" \
        "$HOME/.local/bin"; do
        if [ -n "$dir" ] && [ -x "$dir/uv" ]; then
            printf '%s\n' "$dir/uv"
            return 0
        fi
    done
    return 1
}

if command -v uv >/dev/null 2>&1; then
    UV="uv"
    say "using the uv already on your system ($(uv --version))"
else
    say "installing uv $UV_VERSION (the tool Tomecast uses to manage Python)"
    download "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
    UV="$(installed_uv)" || fail "uv did not install correctly. See https://docs.astral.sh/uv/ for help."
fi

TOOL_DIR="$("$UV" tool dir)"
BIN_DIR="$("$UV" tool dir --bin)"

# Who installed a tomecast command, unless uv did (uv's is a link into its tool folder): pipx
# links it from a folder of its own, and pip --user writes a Python script.
installed_by() {
    if [ -L "$1" ]; then
        case "$(readlink "$1")" in
            "$TOOL_DIR"/*) return 1 ;;
            *pipx/venvs/*) echo pipx ;;
            *) echo other ;;
        esac
    elif head -n 1 "$1" 2>/dev/null | grep -q python; then
        echo pip
    else
        echo other
    fi
}

# What to run to remove a copy that pipx or pip installed.
uninstall_command() {
    case "$1" in
        pipx) echo "pipx uninstall tomecast" ;;
        pip) echo "python3 -m pip uninstall tomecast" ;;
    esac
}

if [ -e "$BIN_DIR/tomecast" ] || [ -L "$BIN_DIR/tomecast" ]; then
    if by="$(installed_by "$BIN_DIR/tomecast")"; then
        case "$by" in
            pipx) say "replacing the tomecast command pipx installed; run '$(uninstall_command pipx)' to remove its old copy" ;;
            # pip's uninstall deletes the command by name, so it would take this one too.
            pip) say "replacing the tomecast command pip installed; to remove its old copy, run '$(uninstall_command pip)' and then this installer again" ;;
            *) say "replacing $BIN_DIR/tomecast, which uv didn't install" ;;
        esac
        say "installing Tomecast"
    else
        say "Tomecast is already installed; upgrading it"
    fi
else
    say "installing Tomecast"
fi

# The extras (such as layout, for --ai-layout) of the Tomecast that uv installed, from uv's
# record of the install, so that updating doesn't take them away: --force below rebuilds the
# tool with only what it's asked for. uv 0.13.7 writes the line as
#   requirements = [{ name = "tomecast", extras = ["layout"], specifier = ">=0.3" }]
# or, with other requirements, each on a line of its own below "requirements = [".
# Prints them comma-separated, or nothing if there's no record, it lists none, or any of them
# isn't a plain name (so the record can't change what's installed).
installed_extras() {
    receipt="$TOOL_DIR/tomecast/uv-receipt.toml"
    [ -f "$receipt" ] && [ -r "$receipt" ] || return 0
    ours='{ name = "tomecast", extras = ['
    # Listed in full: a range such as a-z can take in other letters in some locales.
    plain=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789
    in_requirements=false
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            "requirements = ["*) in_requirements=true ;;
            " "*) ;; # inside the list on the lines above
            *) in_requirements=false ;;
        esac
        [ "$in_requirements" = true ] || continue
        case "$line" in
            *"$ours"*"]"*) ;;
            *) continue ;;
        esac
        list="${line#*"$ours"}"
        list="${list%%]*}"
        extras=""
        while [ -n "$list" ]; do
            item="${list%%,*}"
            case "$list" in
                *,*) list="${list#*,}" ;;
                *) list="" ;;
            esac
            item="${item# }"
            case "$item" in
                \"?*\") item="${item#\"}" ;;
                *) return 0 ;;
            esac
            item="${item%\"}"
            case "$item" in
                [!"$plain"]* | *[!"$plain"] | *[!"$plain"_-]*) return 0 ;;
            esac
            extras="${extras:+$extras,}$item"
        done
        printf '%s\n' "$extras"
        return 0
    done <"$receipt"
}

# The oldest Tomecast this may install: checked below, after uv is done.
floor="$MIN_VERSION"
extras=""
if [ -z "$PACKAGE" ]; then
    extras="$(installed_extras)" || extras=""
    if [ -n "$extras" ]; then
        floor="$EXTRAS_MIN_VERSION"
        say "keeping its optional extras: $extras"
    fi
    PACKAGE="tomecast${extras:+[$extras]}>=$floor"
fi

# Install and update in one: --force builds the tool's environment afresh, so an install on
# a Python that's gone (removed by a distro upgrade) or too old to update (3.11) is rebuilt,
# and it replaces a tomecast command that uv didn't install. Only uv's own Python, which it
# downloads if needed: Fedora's packaged uv is set to prefer the system's Python, and to
# download one only when asked.
install_tomecast() {
    UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_DOWNLOADS=automatic \
        "$UV" tool install --force --upgrade --python "$PYTHON_VERSION" "$@" "$PACKAGE"
}
# uv remembers PyPI's package list for a few minutes; this flag asks again for Tomecast only,
# so a release published moments ago is picked up. Older uv versions get the plain command.
if ! { install_tomecast --refresh-package tomecast 2>/dev/null || install_tomecast; }; then
    if [ -n "$extras" ]; then
        # uv stops before it changes anything when it can't find versions that fit, so the
        # Tomecast that was there usually still runs. Say so, and how to update without them.
        # A download or build that fails later leaves none (--force took the old one away).
        say "uv couldn't install Tomecast with the optional extras it had ($extras). Its message is above."
        without="$UV tool install --force --managed-python --python $PYTHON_VERSION 'tomecast>=$MIN_VERSION'"
        if old="$("$BIN_DIR/tomecast" --version 2>/dev/null)"; then
            say "the Tomecast you had${old:+ ($old)} is still installed and works."
            say "to update without the extras, run: $without"
            fail "Tomecast wasn't updated. See $HELP"
        fi
        say "Tomecast doesn't start now. To install it without the extras, run: $without"
        fail "Tomecast wasn't installed. See $HELP"
    fi
    fail "uv couldn't install Tomecast (its message is above). See $HELP"
fi

version="$("$BIN_DIR/tomecast" --version)" || fail "Tomecast installed, but didn't start. Please open an issue."
at_least "${version##* }" "$floor" ||
    fail "uv installed $version, but Tomecast $floor or newer is needed. Please open an issue."

say "done! $version is installed."

# Another tomecast command earlier on PATH would run instead of this one.
if found="$(command -v tomecast)" && by="$(installed_by "$found")"; then
    if [ "$by" = other ]; then
        say "note: 'tomecast' runs $found, which isn't this one. Remove it, or run $BIN_DIR/tomecast."
    else
        say "note: 'tomecast' runs an older copy that $by installed, at $found. Run '$(uninstall_command "$by")' to remove it."
    fi
fi

# Add Tomecast to the app launcher and the EPUB "Open with" menu. Optional: never fails the install.
if "$BIN_DIR/tomecast" desktop-entry install >/dev/null 2>&1; then
    say "added Tomecast to your app launcher: open it and search for 'Tomecast'."
else
    say "couldn't add Tomecast to your app launcher. Try 'tomecast desktop-entry install' later."
fi
case ":$PATH:" in
    *":$BIN_DIR:"*) say "run 'tomecast --help' to get started." ;;
    *)
        # Adds uv's tool folder to PATH in your shell's startup file (bash, zsh, fish…).
        "$UV" tool update-shell >/dev/null 2>&1 || true
        say "open a new terminal, then run 'tomecast --help' to get started."
        ;;
esac
