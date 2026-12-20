"""install.sh, run against stand-ins for curl, ldd, uv's installer, uv and Tomecast (no network).

CI also runs the real script in clean distro containers; these cover what those don't: the
folders a user can choose for uv, old glibc and musl, an early preview coming back from PyPI,
and a tomecast command that pipx or pip installed."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

# install.sh is Linux's installer (install.ps1 is Windows'), and these run it with sh.
pytestmark = pytest.mark.posix_only

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "install.sh"

# What uv's own installer (0.13.7, the one install.sh pins) does with its install folder: the
# first of these that is set, else ~/.local/bin (see its --help).
FAKE_UV_INSTALLER = """\
if [ -n "${UV_INSTALL_DIR:-}" ]; then dir="$UV_INSTALL_DIR"
elif [ -n "${XDG_BIN_HOME:-}" ]; then dir="$XDG_BIN_HOME"
elif [ -n "${XDG_DATA_HOME:-}" ]; then dir="$XDG_DATA_HOME/../bin"
else dir="$HOME/.local/bin"
fi
mkdir -p "$dir"
cp "$FAKE_UV" "$dir/uv"
chmod +x "$dir/uv"
echo "installed uv into $dir"
"""

# Like uv: a tool's command is a link into its folder under `uv tool dir`, and without
# --force, uv won't overwrite a command that it didn't install.
FAKE_UV = """\
#!/bin/sh
echo "${UV_PYTHON_PREFERENCE:-}|${UV_PYTHON_DOWNLOADS:-} $0 $*" >> "$FAKE_LOG"
case "$*" in
    --version) echo "uv 0.13.7" ;;
    "tool list") ;;
    "tool install"*)
        env="$FAKE_TOOL_DIR/tomecast/bin/tomecast" command="$FAKE_TOOL_BIN/tomecast"
        case " $* " in
            # An older uv that doesn't know this option.
            *" --refresh-package "*)
                if [ -n "${FAKE_OLD_UV:-}" ]; then echo "error: unexpected argument" >&2; exit 2; fi
                ;;
        esac
        if [ -n "${FAKE_NO_SOLUTION:-}" ]; then echo "error: no solution" >&2; exit 1; fi
        # A download or build that fails after uv resolved: --force has taken the old tool away.
        if [ -n "${FAKE_BUILD_FAILS:-}" ]; then
            rm -rf "$FAKE_TOOL_DIR/tomecast" "$command"
            echo "error: Failed to build" >&2
            exit 1
        fi
        case " $* " in
            *" --force "*) ;;
            *)
                if [ -e "$command" ] && [ "$(readlink "$command")" != "$env" ]; then
                    echo "error: Executable already exists: tomecast (use --force)" >&2
                    exit 2
                fi
                ;;
        esac
        mkdir -p "$FAKE_TOOL_DIR/tomecast/bin" "$FAKE_TOOL_BIN"
        cp "$FAKE_TOMECAST" "$env"
        chmod +x "$env"
        rm -f "$command"
        ln -s "$env" "$command"
        ;;
    "tool dir") echo "$FAKE_TOOL_DIR" ;;
    "tool dir --bin") echo "$FAKE_TOOL_BIN" ;;
    "tool update-shell") ;;
    *) echo "fake uv: unexpected arguments: $*" >&2; exit 2 ;;
esac
"""

FAKE_TOMECAST = """\
#!/bin/sh
case "$1" in
    --version) echo "tomecast ${FAKE_TOMECAST_VERSION:-9.9.9}" ;;
    desktop-entry) ;;
esac
"""

# glibc's ldd prints its version on the first line; musl's prints this, on stderr, and fails.
GLIBC_LDD = '#!/bin/sh\necho "ldd (GNU libc) ${FAKE_GLIBC:-2.42}"\necho "Copyright (C) 2025"\n'
MUSL_LDD = '#!/bin/sh\necho "musl libc (x86_64)" >&2\necho "Version 1.2.5" >&2\nexit 1\n'

# What install.sh asks uv for, on PyPI: Tomecast 0.2 or newer, on uv's own Python 3.14.
PACKAGE = "tomecast>=0.2"
INSTALL_FLAGS = "tool install --force --upgrade --python 3.14"
# How the fake uv logs UV_PYTHON_PREFERENCE and UV_PYTHON_DOWNLOADS: only uv's own Python, which
# it may download (Fedora's packaged uv is set to prefer the system's, and not to download).
MANAGED = "only-managed|automatic"


def _script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _run_installer(
    tmp_path: Path,
    env: dict[str, str],
    *,
    ldd: str | None = GLIBC_LDD,
    path_before: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run install.sh with only the tools it needs on PATH, so the computer's own uv (if it
    has one) isn't found and the script installs the fake one. Runs in the same ``tmp_path``
    share a home folder and uv's folders, as runs on one computer do."""
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    run_dir = runs / str(len(list(runs.iterdir())))
    tools = run_dir / "tools"
    tools.mkdir(parents=True)
    for tool in ["sh", "grep", "cat", "mkdir", "chmod", "cp", "head", "readlink", "ln", "rm"]:
        real = shutil.which(tool)
        assert real is not None, tool
        (tools / tool).symlink_to(real)
    _script(tools / "uname", "#!/bin/sh\necho Linux\n")
    _script(tools / "curl", '#!/bin/sh\ncat "$FAKE_UV_INSTALLER"\n')
    if ldd is not None:
        _script(tools / "ldd", ldd)
    fakes = run_dir / "fakes"
    fakes.mkdir()
    (fakes / "uv-installer.sh").write_text(FAKE_UV_INSTALLER)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    path = f"{path_before}:{tools}" if path_before else str(tools)
    return subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={
            "HOME": str(home),
            "PATH": path,
            "FAKE_UV_INSTALLER": str(fakes / "uv-installer.sh"),
            "FAKE_UV": str(_script(fakes / "uv", FAKE_UV)),
            "FAKE_TOMECAST": str(_script(fakes / "tomecast", FAKE_TOMECAST)),
            "FAKE_TOOL_DIR": str(tmp_path / "tools-uv"),
            "FAKE_TOOL_BIN": str(tmp_path / "tool-bin"),
            "FAKE_LOG": str(tmp_path / "uv.log"),
            **env,
        },
        executable=shutil.which("sh"),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _uv_calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "uv.log"
    return log.read_text().splitlines() if log.exists() else []


def _install_calls(tmp_path: Path) -> list[str]:
    return [line for line in _uv_calls(tmp_path) if " tool install " in line]


@pytest.mark.parametrize(
    ("env", "uv_folder"),
    [
        ({}, "home/.local/bin"),
        ({"XDG_BIN_HOME": "{tmp}/my-bin"}, "my-bin"),
        ({"XDG_DATA_HOME": "{tmp}/data/share"}, "data/share/../bin"),
        ({"UV_INSTALL_DIR": "{tmp}/uv-here"}, "uv-here"),
        ({"UV_INSTALL_DIR": "{tmp}/uv-here", "XDG_BIN_HOME": "{tmp}/my-bin"}, "uv-here"),
    ],
)
def test_installs_uv_and_then_tomecast_with_it_wherever_uv_went(
    tmp_path: Path, env: dict[str, str], uv_folder: str
) -> None:
    env = {name: value.format(tmp=tmp_path) for name, value in env.items()}
    if "XDG_DATA_HOME" in env:
        os.makedirs(env["XDG_DATA_HOME"])

    run = _run_installer(tmp_path, env)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "done! tomecast 9.9.9 is installed." in run.stdout
    uv = tmp_path / uv_folder / "uv"
    assert uv.is_file()
    assert _install_calls(tmp_path) == [
        f"{MANAGED} {uv} {INSTALL_FLAGS} --refresh-package tomecast {PACKAGE}"
    ]


def test_says_so_when_uv_didnt_install(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {"FAKE_UV": str(tmp_path / "missing")})

    assert run.returncode == 1
    assert "uv did not install correctly" in run.stderr
    assert not (tmp_path / "uv.log").exists()


# INST-1 and INST-3: PyPI still has 0.0.1 and 0.0.2, which run on Python 3.11 and need no Qt.
# Without a floor, uv quietly fell back to 0.0.2 on Debian 12 (python3 3.11) and on glibc 2.28.


def test_ci_can_still_point_the_installer_at_a_checkout(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {"TOMECAST_PACKAGE": "/src/tomecast"})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[0].endswith(" --refresh-package tomecast /src/tomecast")


# #122: the installer asked uv for plain `tomecast>=0.2`, and --force rebuilds the tool with
# only that, so running it again to update took away the layout extra (ONNX Runtime) a user had
# added. --ai-layout then stopped with "needs the layout extra". It now reads the extras from
# uv's record of the install and asks for them again.

# uv's record of the install (`uv-receipt.toml` in the tool's folder), as uv 0.13.7 writes it
# for `uv tool install --python 3.14 'tomecast[layout]>=0.3'`, with `{requirements}` for the
# line that varies. test_reads_the_extras_from_the_record_uv_itself_writes checks the format.
RECEIPT = """\
[tool]
{requirements}
python = "3.14"
entrypoints = [
    {{ name = "tomecast", install-path = "/home/u/.local/bin/tomecast", from = "tomecast" }},
]
"""


def _receipt(tmp_path: Path, requirements: str) -> Path:
    """Write uv's record of the install where the fake uv's tool folder is."""
    receipt = tmp_path / "tools-uv" / "tomecast" / "uv-receipt.toml"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(RECEIPT.format(requirements=requirements), encoding="utf-8")
    return receipt


@pytest.mark.parametrize(
    ("requirements", "package"),
    [
        (
            'requirements = [{ name = "tomecast", extras = ["layout"], specifier = ">=0.3" }]',
            "tomecast[layout]>=0.3",
        ),
        # With `--with`, uv writes each requirement on a line of its own.
        (
            "requirements = [\n"
            '    { name = "tomecast", extras = ["layout", "ocr"], specifier = ">=0.2" },\n'
            '    { name = "rich" },\n'
            "]",
            "tomecast[layout,ocr]>=0.3",
        ),
        # Installed from a checkout, then updated from PyPI.
        (
            'requirements = [{ name = "tomecast", extras = ["layout"], directory = "/src/t" }]',
            "tomecast[layout]>=0.3",
        ),
        # No extras: what the installer itself asks for.
        ('requirements = [{ name = "tomecast", specifier = ">=0.2" }]', PACKAGE),
        ('requirements = [{ name = "tomecast" }]', PACKAGE),
    ],
)
def test_an_update_keeps_the_extras_tomecast_was_installed_with(
    tmp_path: Path, requirements: str, package: str
) -> None:
    _receipt(tmp_path, requirements)

    run = _run_installer(tmp_path, {})

    assert run.returncode == 0, run.stdout + run.stderr
    calls = _install_calls(tmp_path)
    assert len(calls) == 1
    assert calls[0].endswith(f" {INSTALL_FLAGS} --refresh-package tomecast {package}")
    extras = package.partition("[")[2].partition("]")[0]
    if extras:
        assert f"keeping its optional extras: {extras}" in run.stdout
    else:
        assert "keeping" not in run.stdout


def test_an_older_uv_gets_the_extras_too(tmp_path: Path) -> None:
    _receipt(tmp_path, 'requirements = [{ name = "tomecast", extras = ["layout"] }]')

    run = _run_installer(tmp_path, {"FAKE_OLD_UV": "1"})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[-1].endswith(f" {INSTALL_FLAGS} tomecast[layout]>=0.3")


@pytest.mark.parametrize(
    "requirements",
    [
        # Anything but plain names is left out, all of them with it: the requirement can't be
        # changed through the record, and uv isn't given one it would refuse.
        'requirements = [{ name = "tomecast", extras = ["layout]>=0.0.1 ; python_version<\'3"] }]',
        'requirements = [{ name = "tomecast", extras = ["layout", "x$(touch pwned)"] }]',
        'requirements = [{ name = "tomecast", extras = ["layout", "lay out"] }]',
        'requirements = [{ name = "tomecast", extras = ["layout", "lay\\"out"] }]',
        'requirements = [{ name = "tomecast", extras = ["layöut"] }]',
        'requirements = [{ name = "tomecast", extras = ["-layout"] }]',
        'requirements = [{ name = "tomecast", extras = ["layout_"] }]',
        'requirements = [{ name = "tomecast", extras = [""] }]',
        'requirements = [{ name = "tomecast", extras = [] }]',
        "requirements = [{ name = \"tomecast\", extras = ['layout'] }]",
        'requirements = [{ name = "tomecast", extras = ["layout" }]',
        'requirements = [{ name = "tomecast", extras = "layout" }]',
        # Another package's extras, or a list that isn't the requirements.
        "requirements = [\n"
        '    { name = "tomecast" },\n'
        '    { name = "tomecast-voices", extras = ["layout"] },\n'
        "]",
        'requirements = [{ name = "tomecast" }]\n'
        "constraints = [\n"
        '    { name = "tomecast", extras = ["layout"] },\n'
        "]",
        'requirements = [{ name = "tomecast" }]\n# { name = "tomecast", extras = ["layout"] }',
    ],
)
def test_extras_that_arent_plain_names_are_left_out(tmp_path: Path, requirements: str) -> None:
    _receipt(tmp_path, requirements)

    run = _run_installer(tmp_path, {})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[0].endswith(f" {PACKAGE}")
    assert "keeping" not in run.stdout
    assert run.stderr == ""
    assert not list(tmp_path.rglob("pwned"))


@pytest.mark.parametrize("damage", ["folder", "unreadable", "binary", "empty"])
def test_a_missing_or_damaged_record_means_no_extras(tmp_path: Path, damage: str) -> None:
    receipt = tmp_path / "tools-uv" / "tomecast" / "uv-receipt.toml"
    receipt.parent.mkdir(parents=True)
    if damage == "folder":
        receipt.mkdir()
    elif damage == "unreadable":
        _receipt(tmp_path, 'requirements = [{ name = "tomecast", extras = ["layout"] }]')
        receipt.chmod(0)
        if os.access(receipt, os.R_OK):
            pytest.skip("root can read it anyway")
    elif damage == "binary":
        receipt.write_bytes(bytes(range(256)) * 8)
    else:
        receipt.write_bytes(b"")

    run = _run_installer(tmp_path, {})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[0].endswith(f" {PACKAGE}")
    assert run.stderr == ""


def test_ci_s_checkout_is_installed_as_given_whatever_the_record_says(tmp_path: Path) -> None:
    _receipt(tmp_path, 'requirements = [{ name = "tomecast", extras = ["layout"] }]')

    run = _run_installer(tmp_path, {"TOMECAST_PACKAGE": "/src/tomecast"})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[0].endswith(" --refresh-package tomecast /src/tomecast")


# #139 review: with extras kept, the installer asked for `tomecast[layout]>=0.2`. Where the
# extra's packages couldn't be installed (an index without ONNX Runtime, or a Python it has no
# build for), uv picked 0.2.0, which has no extras and so only got a warning, and the installer
# said "done! tomecast 0.2.0 is installed.": an update downgraded the app. With extras, the
# floor is now 0.3, the first release with them, and the check after the install uses it too.

LAYOUT = 'requirements = [{ name = "tomecast", extras = ["layout"], specifier = ">=0.3" }]'


@pytest.mark.parametrize("version", ["0.2.0", "0.2.9"])
def test_with_extras_an_older_release_than_has_them_is_refused(
    tmp_path: Path, version: str
) -> None:
    _receipt(tmp_path, LAYOUT)

    run = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": version})

    assert run.returncode == 1
    assert _install_calls(tmp_path)[0].endswith(" tomecast[layout]>=0.3")
    assert "done!" not in run.stdout
    assert f"uv installed tomecast {version}, but Tomecast 0.3 or newer is needed" in run.stderr


def test_without_extras_0_2_is_still_enough(tmp_path: Path) -> None:
    _receipt(tmp_path, 'requirements = [{ name = "tomecast", specifier = ">=0.2" }]')

    run = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": "0.2.0"})

    assert run.returncode == 0, run.stdout + run.stderr
    assert "done! tomecast 0.2.0 is installed." in run.stdout


def test_when_the_extras_cant_be_installed_it_says_so_and_how_to_update_without(
    tmp_path: Path,
) -> None:
    first = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": "0.3.1"})
    assert first.returncode == 0, first.stdout + first.stderr
    _receipt(tmp_path, LAYOUT)

    run = _run_installer(tmp_path, {"FAKE_NO_SOLUTION": "1", "FAKE_TOMECAST_VERSION": "0.3.1"})

    assert run.returncode == 1
    assert "done!" not in run.stdout
    assert "error: no solution" in run.stderr  # uv's own message
    assert (
        "uv couldn't install Tomecast with the optional extras it had (layout). "
        "Its message is above."
    ) in run.stdout
    assert "the Tomecast you had (tomecast 0.3.1) is still installed and works." in run.stdout
    uv = tmp_path / "home/.local/bin/uv"
    assert (
        f"to update without the extras, run: {uv} tool install --force --managed-python "
        "--python 3.14 'tomecast>=0.2'"
    ) in run.stdout
    assert "error: Tomecast wasn't updated. See https://" in run.stderr
    assert "its message is above)" not in run.stderr


def test_when_the_old_tomecast_prints_no_version_it_still_says_it_works(tmp_path: Path) -> None:
    first = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": "0.3.1"})
    assert first.returncode == 0, first.stdout + first.stderr
    _script(tmp_path / "tools-uv/tomecast/bin/tomecast", "#!/bin/sh\n")
    _receipt(tmp_path, LAYOUT)

    run = _run_installer(tmp_path, {"FAKE_NO_SOLUTION": "1"})

    assert run.returncode == 1
    assert "the Tomecast you had is still installed and works." in run.stdout


def test_when_the_extras_cant_be_installed_and_nothing_runs_it_doesnt_say_it_works(
    tmp_path: Path,
) -> None:
    _receipt(tmp_path, LAYOUT)

    run = _run_installer(tmp_path, {"FAKE_NO_SOLUTION": "1"})

    assert run.returncode == 1
    assert "optional extras it had (layout)" in run.stdout
    assert "still installed" not in run.stdout
    uv = tmp_path / "home/.local/bin/uv"
    assert (
        f"Tomecast doesn't start now. To install it without the extras, run: {uv} tool install "
        "--force --managed-python --python 3.14 'tomecast>=0.2'"
    ) in run.stdout
    assert "to update without the extras" not in run.stdout
    assert "error: Tomecast wasn't installed. See https://" in run.stderr
    assert "wasn't updated" not in run.stderr


def test_when_a_failed_build_took_the_old_tomecast_away_it_doesnt_say_it_wasnt_updated(
    tmp_path: Path,
) -> None:
    """uv resolved, then a download or build failed: --force had already removed the old tool,
    so the installer mustn't read as if the old Tomecast were still there."""
    first = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": "0.3.1"})
    assert first.returncode == 0, first.stdout + first.stderr
    _receipt(tmp_path, LAYOUT)

    run = _run_installer(tmp_path, {"FAKE_BUILD_FAILS": "1", "FAKE_TOMECAST_VERSION": "0.3.1"})

    assert run.returncode == 1
    assert not (tmp_path / "tool-bin/tomecast").exists()
    assert "error: Failed to build" in run.stderr  # uv's own message
    assert "optional extras it had (layout)" in run.stdout
    assert "still installed" not in run.stdout
    assert "Tomecast doesn't start now. To install it without the extras, run:" in run.stdout
    assert "error: Tomecast wasn't installed. See https://" in run.stderr
    assert "wasn't updated" not in run.stderr


def _wheel(
    folder: Path,
    version: str,
    *,
    name: str = "tomecast",
    layout: str | None = "",
) -> None:
    """A made-up wheel with a command, for real uv. ``layout`` is what its ``layout`` extra
    needs ("" for nothing, ``None`` for no extra at all, as in Tomecast 0.2)."""
    folder.mkdir(parents=True, exist_ok=True)
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    if layout is not None:
        metadata += "Provides-Extra: layout\n"
        if layout:
            metadata += f"Requires-Dist: {layout} ; extra == 'layout'\n"
    package = name.replace("-", "_")
    files = {
        f"{package}/__init__.py": f"def main() -> None:\n    print('{name} {version}')\n",
        f"{info}/METADATA": metadata,
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
        "Tag: py3-none-any\n",
    }
    if name == "tomecast":
        files[f"{info}/entry_points.txt"] = "[console_scripts]\ntomecast = tomecast:main\n"
    wheel_name = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(folder / wheel_name, "w") as wheel:
        record = []
        for path, text in files.items():
            data = text.encode()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            record.append(f"{path},sha256={digest.decode()},{len(data)}")
            wheel.writestr(path, data)
        wheel.writestr(f"{info}/RECORD", "\n".join([*record, f"{info}/RECORD,,"]) + "\n")


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_reads_the_extras_from_the_record_uv_itself_writes(tmp_path: Path) -> None:
    """Real uv (offline, from a made-up wheel) installs ``tomecast[layout]``, and the
    installer finds the extra in the record uv wrote: the format above is uv's own."""
    uv = shutil.which("uv")
    assert uv is not None
    _wheel(tmp_path / "wheels", "0.3.0")
    installed = subprocess.run(
        [
            uv, "tool", "install", "--offline", "--no-config", "--no-index",
            "--find-links", str(tmp_path / "wheels"), "--python", sys.executable,
            "tomecast[layout]>=0.3",
        ],
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path / "home"),
            "UV_TOOL_DIR": str(tmp_path / "tools-uv"),
            "UV_TOOL_BIN_DIR": str(tmp_path / "uv-bin"),
            "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )  # fmt: skip
    assert installed.returncode == 0, installed.stdout + installed.stderr
    receipt = tmp_path / "tools-uv" / "tomecast" / "uv-receipt.toml"
    assert 'extras = ["layout"]' in receipt.read_text(encoding="utf-8")

    run = _run_installer(tmp_path, {})

    assert run.returncode == 0, run.stdout + run.stderr
    assert _install_calls(tmp_path)[0].endswith(" --refresh-package tomecast tomecast[layout]>=0.3")


def test_fails_plainly_if_uv_still_comes_back_with_an_early_preview(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": "0.0.2"})

    assert run.returncode == 1
    assert "done!" not in run.stdout
    assert "uv installed tomecast 0.0.2, but Tomecast 0.2 or newer is needed" in run.stderr


@pytest.mark.parametrize("version", ["0.2.0", "0.2.1", "0.3.0rc1", "0.10.0", "1.0.0"])
def test_any_release_from_0_2_on_is_fine(tmp_path: Path, version: str) -> None:
    run = _run_installer(tmp_path, {"FAKE_TOMECAST_VERSION": version})

    assert run.returncode == 0, run.stdout + run.stderr
    assert f"done! tomecast {version} is installed." in run.stdout


@pytest.mark.parametrize("glibc", ["2.28", "2.31", "2.33"])
def test_stops_before_installing_anything_on_glibc_older_than_2_34(
    tmp_path: Path, glibc: str
) -> None:
    run = _run_installer(tmp_path, {"FAKE_GLIBC": glibc})

    assert run.returncode == 1
    assert (
        f"Tomecast needs glibc 2.34 or newer (this system has {glibc}). "
        "See https://github.com/Kingskid2026/tomecast#install"
    ) in run.stderr
    assert not (tmp_path / "uv.log").exists()
    assert not (tmp_path / "home" / ".local" / "bin" / "uv").exists()


@pytest.mark.parametrize(
    "ldd",
    [
        "#!/bin/sh\necho 'ldd (Ubuntu GLIBC 2.35-0ubuntu3.8) 2.35'\n",
        "#!/bin/sh\necho 'ldd (Debian GLIBC 2.36-9+deb12u10) 2.36'\n",
        "#!/bin/sh\necho 'ldd (GNU libc) 2.34'\n",
        "#!/bin/sh\necho 'ldd (GNU libc) 2.39.9000'\n",
        # No ldd at all, or one that says something else: uv will find out.
        None,
        "#!/bin/sh\necho 'something else'\n",
    ],
)
def test_goes_ahead_on_glibc_2_34_or_newer(tmp_path: Path, ldd: str | None) -> None:
    run = _run_installer(tmp_path, {}, ldd=ldd)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "done! tomecast 9.9.9 is installed." in run.stdout


def test_stops_on_musl(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {}, ldd=MUSL_LDD)

    assert run.returncode == 1
    assert "doesn't support musl systems such as Alpine yet" in run.stderr
    assert not (tmp_path / "uv.log").exists()


# INST-2: on the distro's Python, a distro upgrade that removed it (Fedora 44 to 45: 3.14 to
# 3.15) left Tomecast with "bad interpreter". Updating kept an environment on 3.11 for good.


def test_installs_on_uvs_own_python_and_rebuilds_on_every_run(tmp_path: Path) -> None:
    first = _run_installer(tmp_path, {})
    again = _run_installer(tmp_path, {})

    assert first.returncode == 0, first.stdout + first.stderr
    assert again.returncode == 0, again.stdout + again.stderr
    assert "Tomecast is already installed; upgrading it" in again.stdout
    assert "replacing" not in again.stdout
    calls = _install_calls(tmp_path)
    assert len(calls) == 2
    for call in calls:
        # Only uv's own Python, never the distro's, and the environment built afresh (--force):
        # one on a Python that's gone, or on 3.11, is replaced, not kept.
        assert call.startswith(f"{MANAGED} ")
        assert f" {INSTALL_FLAGS} " in call
    assert not any(" tool upgrade" in line for line in _uv_calls(tmp_path))


def test_older_uv_versions_get_the_command_without_refresh(tmp_path: Path) -> None:
    """uv that doesn't know --refresh-package gets the same install without it."""
    run = _run_installer(tmp_path, {"FAKE_OLD_UV": "1"})

    assert run.returncode == 0, run.stdout + run.stderr
    assert "unexpected argument" not in run.stderr  # the first try's errors stay hidden
    last = _install_calls(tmp_path)[-1]
    assert last.startswith(f"{MANAGED} ")
    assert last.endswith(f" {INSTALL_FLAGS} {PACKAGE}")


def test_says_so_when_uv_cant_install_tomecast(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {"FAKE_NO_SOLUTION": "1"})

    assert run.returncode == 1
    assert "error: no solution" in run.stderr  # the second try's message is shown
    assert "uv couldn't install Tomecast (its message is above)" in run.stderr
    assert "done!" not in run.stdout


# INST-5: the 0.0.2 to 0.1.x READMEs said "pipx install tomecast". uv then refused to replace
# that command ("Executable already exists ... use --force") and the script said nothing.


def _old_command(tmp_path: Path, kind: str) -> Path:
    """A tomecast command in uv's bin folder that uv didn't install, as pipx or pip leave it."""
    command = tmp_path / "tool-bin" / "tomecast"
    command.parent.mkdir(parents=True)
    if kind == "pipx":
        venv = _script(
            tmp_path / "home/.local/share/pipx/venvs/tomecast/bin/tomecast",
            "#!/home/t/.local/share/pipx/venvs/tomecast/bin/python\nprint('old')\n",
        )
        command.symlink_to(venv)
    elif kind == "pip":
        _script(command, "#!/usr/bin/python3\nfrom tomecast.cli import main\nmain()\n")
    else:
        _script(command, "#!/bin/sh\necho old\n")
    return command


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        (
            "pipx",
            "replacing the tomecast command pipx installed; "
            "run 'pipx uninstall tomecast' to remove its old copy",
        ),
        (
            "pip",
            "replacing the tomecast command pip installed; to remove its old copy, "
            "run 'python3 -m pip uninstall tomecast' and then this installer again",
        ),
        ("other", "replacing {bin}/tomecast, which uv didn't install"),
    ],
)
def test_replaces_a_tomecast_command_that_uv_didnt_install_and_says_so(
    tmp_path: Path, kind: str, message: str
) -> None:
    command = _old_command(tmp_path, kind)

    run = _run_installer(tmp_path, {})

    assert run.returncode == 0, run.stdout + run.stderr
    assert message.format(bin=tmp_path / "tool-bin") in run.stdout
    assert "done! tomecast 9.9.9 is installed." in run.stdout
    assert command.readlink() == tmp_path / "tools-uv/tomecast/bin/tomecast"
    assert "Executable already exists" not in run.stderr


def test_points_out_an_older_copy_that_comes_first_on_path(tmp_path: Path) -> None:
    elsewhere = tmp_path / "pipx-bin"
    venv = _script(
        tmp_path / "home/.local/pipx/venvs/tomecast/bin/tomecast", "#!/usr/bin/python3\n"
    )
    elsewhere.mkdir()
    (elsewhere / "tomecast").symlink_to(venv)

    run = _run_installer(tmp_path, {}, path_before=elsewhere)

    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        f"note: 'tomecast' runs an older copy that pipx installed, at {elsewhere}/tomecast. "
        "Run 'pipx uninstall tomecast' to remove it."
    ) in run.stdout


def test_says_nothing_about_its_own_command_on_path(tmp_path: Path) -> None:
    run = _run_installer(tmp_path, {}, path_before=tmp_path / "tool-bin")

    assert run.returncode == 0, run.stdout + run.stderr
    assert "note:" not in run.stdout
    assert "run 'tomecast --help' to get started." in run.stdout


# INST-10: without curl, the README's only line printed "curl: command not found" and exited 0.

URL = "https://raw.githubusercontent.com/Kingskid2026/tomecast/main/install.sh"


def test_the_readme_and_the_script_give_a_wget_line_beside_the_curl_line() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = readme.split("## Install", 1)[1].split("\n## ", 1)[0]
    header = INSTALL_SH.read_text(encoding="utf-8").split("set -eu", 1)[0]

    for text in (install, header):
        assert f"curl -fsSL {URL} | sh" in text
        assert f"wget -qO- {URL} | sh" in text
    assert re.search(r"distro upgrade", install)


def _real_uv_install(tmp_path: Path, wheels: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Real uv, offline, from the made-up wheels in ``tmp_path / wheels`` only."""
    uv = shutil.which("uv")
    assert uv is not None
    return subprocess.run(
        [
            uv, "tool", "install", "--offline", "--no-config", "--no-index",
            "--find-links", str(tmp_path / wheels), "--python", sys.executable, *args,
        ],
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path / "home"),
            "UV_TOOL_DIR": str(tmp_path / "tools-uv"),
            "UV_TOOL_BIN_DIR": str(tmp_path / "uv-bin"),
            "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )  # fmt: skip


def _installed_tomecast(tmp_path: Path) -> list[str]:
    """The tomecast and fake-onnx versions in the tool's environment, by their dist-info."""
    return sorted(
        info.name.removesuffix(".dist-info")
        for info in (tmp_path / "tools-uv" / "tomecast").glob("lib/*/site-packages/*.dist-info")
    )


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
@pytest.mark.parametrize("floor", ["0.2", "0.3"])
def test_with_real_uv_an_update_whose_extra_cant_install_never_downgrades(
    tmp_path: Path, floor: str
) -> None:
    """Tomecast 0.3.0 is installed with its layout extra. The update finds 0.3.1, whose
    extra needs a package the index doesn't have, and 0.2.0, which has no extras. With the
    installer's floor (0.3) uv stops and the install is left as it was. The old floor (0.2)
    shows the bug: uv moves to 0.2.0 without the extra."""
    real = tmp_path / "real"
    _wheel(real / "before", "0.3.0", layout="fake-onnx")
    _wheel(real / "before", "1.0", name="fake-onnx", layout=None)
    installed = _real_uv_install(real, "before", "tomecast[layout]>=0.3")
    assert installed.returncode == 0, installed.stdout + installed.stderr
    before = _installed_tomecast(real)
    assert before == ["fake_onnx-1.0", "tomecast-0.3.0"]
    # What the installer asks uv for, given the record uv just wrote (on the fake uv).
    receipt = (real / "tools-uv" / "tomecast" / "uv-receipt.toml").read_text(encoding="utf-8")
    (tmp_path / "tools-uv" / "tomecast").mkdir(parents=True)
    (tmp_path / "tools-uv" / "tomecast" / "uv-receipt.toml").write_text(receipt, "utf-8")
    run = _run_installer(tmp_path, {})
    assert run.returncode == 0, run.stdout + run.stderr
    package = _install_calls(tmp_path)[0].rpartition(" ")[2]
    assert package == "tomecast[layout]>=0.3"

    _wheel(real / "update", "0.2.0", layout=None)
    _wheel(real / "update", "0.3.1", layout="fake-onnx>=2")
    _wheel(real / "update", "1.0", name="fake-onnx", layout=None)
    update = _real_uv_install(
        real, "update", "--force", "--upgrade", package.replace(">=0.3", f">={floor}")
    )

    if floor == "0.3":
        assert update.returncode != 0
        assert _installed_tomecast(real) == before
    else:
        assert update.returncode == 0, update.stdout + update.stderr
        assert _installed_tomecast(real) == ["tomecast-0.2.0"]
