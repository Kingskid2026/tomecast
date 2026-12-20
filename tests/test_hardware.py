import ctypes
import glob
import stat
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tomecast import hardware
from tomecast.hardware import (
    GpuDevice,
    bus_id,
    cards_missing,
    index_in,
    list_devices,
    pick_device,
    same_card,
    short_name,
    vulkan_possible,
)

GB = 1_000_000_000


def _device(index: int, kind: str, free: int) -> GpuDevice:
    return GpuDevice(index, f"Vulkan{index}", "Some card", kind, free, free * 2)


# --- vulkan_possible --------------------------------------------------------------------------


def test_vulkan_is_possible_with_a_loader_and_a_device_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(ctypes, "CDLL", lambda name: loaded.append(name))
    monkeypatch.setattr(
        glob,
        "glob",
        lambda pattern: ["/dev/dri/renderD128"] if "renderD" in pattern else [],
    )
    assert vulkan_possible() is True
    assert loaded == ["libvulkan.so.1"]


def test_an_nvidia_node_alone_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda name: None)
    monkeypatch.setattr(
        glob, "glob", lambda pattern: ["/dev/nvidia0"] if "nvidia" in pattern else []
    )
    assert vulkan_possible() is True


def test_vulkan_is_not_possible_without_the_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise OSError("libvulkan.so.1: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", missing)
    monkeypatch.setattr(glob, "glob", lambda pattern: ["/dev/dri/renderD128"])
    assert vulkan_possible() is False


def test_vulkan_is_not_possible_without_a_graphics_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda name: None)
    monkeypatch.setattr(glob, "glob", lambda pattern: [])
    assert vulkan_possible() is False


# --- list_devices -----------------------------------------------------------------------------

_LISTING = (
    '{"schema_version":1,"devices":['
    '{"backend":"vulkan","index":0,"name":"Vulkan0","type":"gpu",'
    '"description":"NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",'
    '"memory":{"free_bytes":7333281792,"total_bytes":8546942976}},'
    '{"backend":"vulkan","index":1,"name":"Vulkan1","type":"igpu",'
    '"description":"AMD Radeon 860M Graphics (RADV KRACKAN1)",'
    '"memory":{"free_bytes":9000000000,"total_bytes":20000000000}},'
    '{"backend":"cpu","index":0,"name":"CPU","type":"cpu","description":"AMD Ryzen",'
    '"memory":{"free_bytes":1,"total_bytes":2}}]}'
)


def _executable(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "audiocpp_server"
    script.write_text(f"#!{sys.executable}\n{textwrap.dedent(body)}")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.posix_only
def test_lists_only_the_vulkan_devices(tmp_path: Path) -> None:
    script = _executable(
        tmp_path,
        f"""
        import sys
        assert sys.argv[1:] == ["--backend", "vulkan", "--list-devices", "--json"], sys.argv
        print("ggml_vulkan: Found 2 Vulkan devices:", file=sys.stderr)
        print("{{not json}}")
        print({_LISTING!r})
        print("trailing log line, not json")
        """,
    )

    assert list_devices(script) == [
        GpuDevice(
            0,
            "Vulkan0",
            "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
            "gpu",
            7_333_281_792,
            8_546_942_976,
        ),
        GpuDevice(
            1,
            "Vulkan1",
            "AMD Radeon 860M Graphics (RADV KRACKAN1)",
            "igpu",
            9_000_000_000,
            20_000_000_000,
        ),
    ]


# What audio.cpp 0.9.8's Vulkan build listed on two RTX 3090s (2026-12-20): each card's PCI bus
# ID, and null for the CPU.
_TWINS_LISTING = (
    '{"schema_version":1,"devices":['
    '{"backend":"vulkan","registry":"Vulkan","index":0,"name":"Vulkan0",'
    '"description":"NVIDIA GeForce RTX 3090","type":"gpu","pci_bus_id":"0000:04:00.0",'
    '"memory":{"free_bytes":25541541888,"total_bytes":26027753472}},'
    '{"backend":"vulkan","registry":"Vulkan","index":1,"name":"Vulkan1",'
    '"description":"NVIDIA GeForce RTX 3090","type":"gpu","pci_bus_id":"0000:0a:00.0",'
    '"memory":{"free_bytes":23449567232,"total_bytes":26027753472}},'
    '{"backend":"cpu","registry":"CPU","index":0,"name":"CPU","description":"AMD Ryzen",'
    '"type":"cpu","pci_bus_id":null,"memory":{"free_bytes":1,"total_bytes":2}}]}'
)


@pytest.mark.posix_only
def test_each_cards_bus_id_is_kept(tmp_path: Path) -> None:
    script = _executable(tmp_path, f"print({_TWINS_LISTING!r})")

    devices = list_devices(script)

    assert devices is not None
    assert [(d.index, d.description, d.pci_bus_id) for d in devices] == [
        (0, "NVIDIA GeForce RTX 3090", "0000:04:00.0"),
        (1, "NVIDIA GeForce RTX 3090", "0000:0a:00.0"),
    ]


@pytest.mark.posix_only
def test_a_build_that_doesnt_say_where_a_card_is_lists_it_without_a_bus_id(
    tmp_path: Path,
) -> None:
    script = _executable(tmp_path, f"print({_LISTING!r})")  # before audio.cpp 0.9.8
    devices = list_devices(script)
    assert devices is not None and [d.pci_bus_id for d in devices] == [None, None]


@pytest.mark.parametrize(
    ("value", "spelled"),
    [
        ("0000:0a:00.0", "0000:0a:00.0"),
        ("00000000:0A:00.0", "0000:0a:00.0"),  # as nvidia-smi spells it
        (" 0000:04:00.0 ", "0000:04:00.0"),
        ("04:00.0", "0000:04:00.0"),  # no domain: domain 0
        ("0001:c1:00.1", "0001:c1:00.1"),
        # Not a bus ID in that form: not used, so the card is known by what it is, and an
        # odd spelling never makes a card look missing.
        ("PCI:4:0:0", None),
        ("", None),
        (None, None),
        (4, None),
    ],
)
def test_bus_ids_are_spelled_one_way(value: object, spelled: str | None) -> None:
    assert bus_id(value) == spelled


@pytest.mark.posix_only
def test_a_bus_id_that_isnt_one_is_left_out(tmp_path: Path) -> None:
    listing = _TWINS_LISTING.replace('"0000:04:00.0"', '"somewhere"').replace('"0000:0a:00.0"', "5")
    devices = list_devices(_executable(tmp_path, f"print({listing!r})"))
    assert devices is not None and [d.pci_bus_id for d in devices] == [None, None]


@pytest.mark.posix_only
@pytest.mark.parametrize(
    "body",
    [
        "import sys; sys.exit(3)",
        "print('no json at all')",
        "print('[1, 2, 3]')",
        "print('{\"devices\": 5}')",
        "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
        "",
    ],
)
def test_a_crash_or_odd_output_is_not_knowing_not_no_card(tmp_path: Path, body: str) -> None:
    assert list_devices(_executable(tmp_path, body)) is None  # "couldn't tell", not "none"


@pytest.mark.posix_only
def test_a_list_printed_before_a_failed_exit_is_still_used(tmp_path: Path) -> None:
    # A driver that prints the list, then crashes as it shuts down (#53): the list is the
    # answer, and a card that really doesn't work is caught when the engine starts on it.
    script = _executable(
        tmp_path,
        f"""
        import os, sys
        print({_LISTING!r}, flush=True)
        print("ggml_vulkan: device teardown failed", file=sys.stderr)
        os._exit(3)
        """,
    )
    devices = list_devices(script)
    assert devices is not None and [d.name for d in devices] == ["Vulkan0", "Vulkan1"]

    nothing = _executable(tmp_path, "import sys; print('no json', flush=True); sys.exit(3)")
    assert list_devices(nothing) is None  # no list at all is still "couldn't tell"


@pytest.mark.posix_only
def test_an_empty_list_before_a_failed_exit_isnt_no_card(tmp_path: Path) -> None:
    # A driver that fails to start up lists no cards and then fails: that isn't "no card",
    # which would let a CPU run prove a graphics-card build (#53 review).
    failed = _executable(tmp_path, "import os; print('{\"devices\": []}', flush=True); os._exit(1)")
    assert list_devices(failed) is None
    answered = _executable(tmp_path, "print('{\"devices\": []}')")
    assert list_devices(answered) == []  # the same list with a clean exit is an answer


@pytest.mark.posix_only
def test_an_answer_with_nothing_usable_is_no_card(tmp_path: Path) -> None:
    junk = '{"devices": [5, {"backend": "vulkan"}, {"backend": "vulkan", "index": 1}]}'
    assert list_devices(_executable(tmp_path, f"print({junk!r})")) == []
    assert list_devices(_executable(tmp_path, "print('{\"devices\": []}')")) == []


def test_a_missing_executable_cant_tell(tmp_path: Path) -> None:
    assert list_devices(tmp_path / "nothing-here") is None


@pytest.mark.posix_only
def test_a_hung_executable_times_out_and_cant_tell(tmp_path: Path) -> None:
    script = _executable(tmp_path, "import time; time.sleep(30)")
    started = time.monotonic()
    assert list_devices(script, timeout=0.5) is None  # a stalled card isn't "no card"
    assert time.monotonic() - started < 5


@pytest.mark.posix_only
def test_listing_stops_early_when_the_user_stops(tmp_path: Path) -> None:
    script = _executable(tmp_path, "import time; time.sleep(30)")
    started = time.monotonic()
    stop_at = started + 0.3

    assert list_devices(script, cancelled=lambda: time.monotonic() > stop_at) is None
    assert time.monotonic() - started < 3  # not the 120 s time limit


@pytest.mark.posix_only
def test_missing_memory_counts_as_zero(tmp_path: Path) -> None:
    script = _executable(
        tmp_path,
        """
        print('{"devices":[{"backend":"vulkan","index":2,"name":"Vulkan2","type":"gpu"}]}')
        """,
    )
    assert list_devices(script) == [GpuDevice(2, "Vulkan2", "Vulkan2", "gpu", 0, 0)]


_SPEED_UP = 40.0  # one real second is 40 on the listing's clock


def _fast_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make list_devices' clock run 40 times faster than real time, so a listing that takes
    1.5 real seconds counts as one that took a minute, without the test waiting a minute."""
    start = time.monotonic()
    fast = SimpleNamespace(monotonic=lambda: start + (time.monotonic() - start) * _SPEED_UP)
    monkeypatch.setattr(hardware, "time", fast)


def _slow_to_answer(tmp_path: Path, seconds: float) -> Path:
    """A build whose driver keeps it waiting ``seconds`` (real) before it lists one card."""
    return _executable(
        tmp_path,
        f"""
        import time
        time.sleep({seconds})
        print({_LISTING!r})
        """,
    )


@pytest.mark.posix_only
def test_a_card_slow_to_answer_on_a_busy_machine_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On ambrose-omarchy at load average 90-130 the listing took 12-50 s, sometimes over 60 s,
    # while using about 0.03 s of CPU (waiting on the driver). The old 20 s limit returned
    # None, and the whole book ran on the CPU as if the card were broken.
    _fast_clock(monkeypatch)
    script = _slow_to_answer(tmp_path, 1.5)  # a minute on the listing's clock
    told: list[float] = []

    devices = list_devices(script, slow=lambda: told.append(time.monotonic()))

    assert hardware.LIST_TIMEOUT >= 120
    assert devices is not None and [d.name for d in devices] == ["Vulkan0", "Vulkan1"]
    assert len(told) == 1  # "slow" is said once, however long it waits


@pytest.mark.posix_only
def test_a_quick_answer_isnt_called_slow(tmp_path: Path) -> None:
    told: list[bool] = []
    assert list_devices(_slow_to_answer(tmp_path, 0), slow=lambda: told.append(True))
    assert told == []


@pytest.mark.posix_only
def test_a_stop_still_ends_a_slow_listing_at_once(tmp_path: Path) -> None:
    script = _slow_to_answer(tmp_path, 30)
    started = time.monotonic()
    stop_at = started + 0.3

    assert list_devices(script, cancelled=lambda: time.monotonic() > stop_at) is None
    assert time.monotonic() - started < 3  # not the 120 s time limit


# --- pick_device ------------------------------------------------------------------------------


def test_picks_the_discrete_card_with_the_most_free_memory() -> None:
    picked = pick_device(
        [_device(0, "gpu", 4 * GB), _device(1, "igpu", 20 * GB), _device(2, "gpu", 7 * GB)]
    )
    assert picked is not None
    assert picked.index == 2


def test_picks_a_built_in_card_when_there_is_no_discrete_one() -> None:
    picked = pick_device([_device(0, "igpu", 3 * GB), _device(1, "igpu", 9 * GB)])
    assert picked is not None
    assert picked.index == 1


def test_a_built_in_card_needs_two_gigabytes_free() -> None:
    assert pick_device([_device(0, "igpu", 1_999_999_999)]) is None
    assert pick_device([_device(0, "igpu", 2 * GB)]) is not None


def test_a_discrete_card_is_used_even_with_little_memory() -> None:
    assert pick_device([_device(0, "gpu", 100_000_000)]) is not None


def test_picks_nothing_without_a_usable_card() -> None:
    assert pick_device([]) is None
    assert pick_device([_device(0, "cpu", 50 * GB)]) is None


# --- Which cards two builds both see (the self-check, #66 re-review) -------------------------

_NVIDIA = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
_860M = "AMD Radeon 860M Graphics (RADV KRACKAN1)"


def _card(index: int, kind: str, description: str, free: int = 3 * GB) -> GpuDevice:
    return GpuDevice(index, f"Vulkan{index}", description, kind, free, 20 * GB)


def test_the_same_card_is_known_by_what_it_is_not_its_index_or_free_memory() -> None:
    assert same_card(_card(0, "igpu", _860M, 1 * GB), _card(1, "igpu", _860M, 9 * GB))
    assert not same_card(_card(0, "gpu", _NVIDIA), _card(0, "igpu", _860M))  # same index
    assert not same_card(_card(0, "gpu", _860M), _card(0, "igpu", _860M))  # another kind


def test_a_card_seen_by_one_build_and_not_the_other_is_missing() -> None:
    seen = [_card(0, "gpu", _NVIDIA), _card(1, "igpu", _860M, 1 * GB)]
    assert cards_missing(seen, [_card(0, "igpu", _860M)]) == [seen[0]]  # the discrete card
    assert cards_missing(seen, []) == seen  # whatever their free memory
    # The same cards in another order, with other free memory: nothing is missing.
    assert cards_missing(seen, [_card(0, "igpu", _860M, 9 * GB), _card(1, "gpu", _NVIDIA)]) == []
    # A card only the new build sees isn't missing from anything.
    assert cards_missing([], [_card(0, "gpu", _NVIDIA)]) == []


def test_two_of_the_same_card_are_two_cards() -> None:
    two = [_card(0, "gpu", _NVIDIA), _card(1, "gpu", _NVIDIA)]
    assert cards_missing(two, two[:1]) == [two[1]]
    assert cards_missing(two[:1], two) == []


_3090 = "NVIDIA GeForce RTX 3090"


def _twin(index: int, bus: str | None, free: int = 20 * GB) -> GpuDevice:
    return GpuDevice(index, f"Vulkan{index}", _3090, "gpu", free, 24 * GB, bus)


def test_two_of_the_same_card_are_told_apart_by_their_bus_ids() -> None:
    assert same_card(_twin(0, "0000:04:00.0"), _twin(1, "0000:04:00.0", 9 * GB))
    assert not same_card(_twin(0, "0000:04:00.0"), _twin(0, "0000:0a:00.0"))  # same index
    # Only one side says where it is (a build before audio.cpp 0.9.8): by what it is.
    assert same_card(_twin(0, "0000:04:00.0"), _twin(1, None))
    assert same_card(_twin(0, None), _twin(1, None))


def test_twin_cards_in_reversed_order_are_both_there_by_bus_id() -> None:
    seen = [_twin(0, "0000:04:00.0"), _twin(1, "0000:0a:00.0")]
    reversed_order = [_twin(0, "0000:0a:00.0"), _twin(1, "0000:04:00.0")]
    assert cards_missing(seen, reversed_order) == []
    # Two RTX 3090s, but not the same two: the one at 0a:00.0 is missing.
    assert cards_missing(seen, [_twin(0, "0000:04:00.0"), _twin(1, "0000:0b:00.0")]) == [seen[1]]


def test_another_builds_index_for_the_same_card_is_found_by_its_bus_id() -> None:
    in_use = [_twin(0, "0000:04:00.0"), _twin(1, "0000:0a:00.0")]
    new = [_twin(0, "0000:0a:00.0"), _twin(1, "0000:04:00.0")]  # the other way round
    assert index_in(in_use, new[1]) == 0
    assert index_in(in_use, new[0]) == 1


@pytest.mark.parametrize(
    ("listed", "card"),
    [
        # No bus IDs (builds before audio.cpp 0.9.8): the card's own index, as before.
        ([_twin(0, None), _twin(1, None)], _twin(1, None)),
        ([_twin(0, None), _twin(1, None)], _twin(1, "0000:04:00.0")),
        ([_twin(0, "0000:04:00.0"), _twin(1, "0000:0a:00.0")], _twin(1, None)),
        (None, _twin(1, "0000:04:00.0")),  # the other build didn't answer
        ([_twin(0, "0000:0a:00.0")], _twin(1, "0000:04:00.0")),  # not in its listing
    ],
)
def test_without_a_match_by_bus_id_the_index_is_the_cards_own(
    listed: list[GpuDevice] | None, card: GpuDevice
) -> None:
    assert index_in(listed, card) == 1


def test_only_graphics_cards_can_be_missing() -> None:
    # The CPU, and a software driver (Vulkan's "cpu" kind), aren't cards a run would use.
    assert cards_missing([_card(0, "cpu", "llvmpipe (LLVM 19.1.7, 256 bits)")], []) == []


# --- short_name -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "short"),
    [
        ("NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU", "NVIDIA RTX PRO 1000"),
        ("AMD Radeon 860M Graphics (RADV KRACKAN1)", "AMD RADEON 860M"),
        ("NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA GEFORCE RTX 4060"),
        ("Intel(R) Arc(tm) A770 Graphics (DG2)", "INTEL ARC A770"),
        ("Graphics", "GRAPHICS"),
    ],
)
def test_short_names(description: str, short: str) -> None:
    assert short_name(description) == short
