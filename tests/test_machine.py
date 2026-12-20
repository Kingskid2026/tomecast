import os
from collections.abc import Mapping
from pathlib import Path

import pytest
from machine_factory import (
    AC_OFFLINE,
    AC_ONLINE,
    CHARGING,
    DISCHARGING,
    ON_BATTERY,
    PLUGGED_IN,
    meminfo,
    pin_machine,
    power_supply,
)

from tomecast import machine
from tomecast.machine import (
    LOW_MEMORY,
    LOW_MEMORY_BYTES,
    MIN_FREE_BYTES,
    Machine,
    Memory,
    Power,
    Recommendation,
    memory_note,
    read_memory,
    read_power,
    recommend,
    scan_machine,
    usual_threads,
)

# SYS_NAMES_NEED_POSIX: the tests marked with it copy Linux's /sys, whose names have ":" (not
# allowed in Windows file names) or are symlinks. On Windows, machine.py doesn't read /sys.

GIB = 2**30
DESKTOP = Power(battery=False, on_battery=False)
PLENTY = Memory(16 * GIB, 12 * GIB)


# --- Memory -----------------------------------------------------------------------------------


def test_reads_total_and_available_memory(tmp_path: Path) -> None:
    path = meminfo(tmp_path / "meminfo", total_gib=16, available_gib=9.5)

    assert read_memory(path) == Memory(16 * GIB, round(9.5 * GIB))


def test_reads_the_kernels_own_layout(tmp_path: Path) -> None:
    path = tmp_path / "meminfo"
    path.write_text(
        "MemTotal:       31998496 kB\n"
        "MemFree:         1270880 kB\n"
        "MemAvailable:    8466896 kB\n"
        "Buffers:            1332 kB\n"
        "HugePages_Total:       0\n"
        "Hugepagesize:       2048 kB\n"
    )

    assert read_memory(path) == Memory(31998496 * 1024, 8466896 * 1024)


def test_missing_lines_are_unknown(tmp_path: Path) -> None:
    path = meminfo(tmp_path / "meminfo", total_gib=None, available_gib=None)

    assert read_memory(path) == Memory(None, None)


@pytest.mark.parametrize("text", ["", "garbage\n", "MemTotal: lots kB\n", "MemTotal: 0 kB\n"])
def test_odd_meminfo_is_unknown(tmp_path: Path, text: str) -> None:
    path = tmp_path / "meminfo"
    path.write_text(text)

    assert read_memory(path).total_bytes is None


def test_an_unreadable_meminfo_is_unknown(tmp_path: Path) -> None:
    assert read_memory(tmp_path / "missing") == Memory()
    assert read_memory(tmp_path) == Memory()  # a folder, not a file


# --- Power ------------------------------------------------------------------------------------


def _power(tmp_path: Path, supplies: Mapping[str, Mapping[str, str]]) -> Power:
    return read_power(power_supply(tmp_path / "power_supply", supplies))


def test_no_power_supplies_is_a_desktop(tmp_path: Path) -> None:
    assert _power(tmp_path, {}) == DESKTOP


def test_a_laptop_on_its_charger(tmp_path: Path) -> None:
    assert _power(tmp_path, PLUGGED_IN) == Power(battery=True, on_battery=False)


def test_a_laptop_on_battery(tmp_path: Path) -> None:
    assert _power(tmp_path, ON_BATTERY) == Power(battery=True, on_battery=True)


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_full_battery_on_the_charger_isnt_on_battery(tmp_path: Path) -> None:
    # As the maintainer's laptop reports it: charging stopped at a limit, the charger plugged
    # in, and an ACPI battery with no scope file.
    supplies = {
        "AC": {"type": "Mains", "online": "1"},
        "BAT0": {"type": "Battery", "present": "1", "status": "Not charging", "capacity": "100"},
        "ucsi-source-psy-USBC000:001": {"type": "USB", "scope": "System", "online": "0"},
        "ucsi-source-psy-USBC000:002": {"type": "USB", "scope": "System", "online": "1"},
    }

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=False)


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_usb_c_charger_counts_as_plugged_in(tmp_path: Path) -> None:
    supplies = {
        **DISCHARGING,  # a weak charger: the battery still drains a little
        "ucsi-source-psy-USBC000:001": {"type": "USB", "scope": "System", "online": "1"},
    }

    assert _power(tmp_path, supplies).on_battery is False


def test_a_programmable_usb_supply_counts_as_online(tmp_path: Path) -> None:
    supplies = {**DISCHARGING, "tcpm-source-psy-1-0022": {"type": "USB", "online": "2"}}

    assert _power(tmp_path, supplies).on_battery is False


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_unplugged_usb_c_ports_mean_on_battery(tmp_path: Path) -> None:
    supplies = {
        "BAT0": {"type": "Battery", "status": "Unknown"},
        "ucsi-source-psy-USBC000:001": {"type": "USB", "scope": "System", "online": "0"},
    }

    assert _power(tmp_path, supplies).on_battery is True


def test_a_charger_that_says_offline_means_on_battery_whatever_the_battery_says(
    tmp_path: Path,
) -> None:
    supplies = {**AC_OFFLINE, "BAT0": {"type": "Battery", "status": "Unknown"}}

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=True)


@pytest.mark.parametrize(("status", "on_battery"), [
    ("Discharging", True), ("Charging", False), ("Full", False),
    ("Not charging", None), ("Unknown", None),
])  # fmt: skip
def test_without_a_charger_listed_the_battery_status_decides(
    tmp_path: Path, status: str, on_battery: bool | None
) -> None:
    supplies = {"BAT1": {"type": "Battery", "status": status}}

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=on_battery)


def test_a_charging_battery_beats_an_ac_entry_that_says_offline(tmp_path: Path) -> None:
    # The AC entry follows only the barrel jack while the laptop charges over USB-C (or its
    # update lands a moment after the battery's).
    assert _power(tmp_path, {**AC_OFFLINE, **CHARGING}) == Power(battery=True, on_battery=False)


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_charging_battery_beats_an_idle_usb_c_port(tmp_path: Path) -> None:
    supplies = {
        **CHARGING,
        "ucsi-source-psy-USBC000:001": {"type": "USB", "scope": "System", "online": "0"},
    }

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=False)


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_full_battery_with_the_charger_offline_is_on_battery(tmp_path: Path) -> None:
    supplies = {**AC_OFFLINE, "BAT0": {"type": "Battery", "status": "Full"}}

    assert _power(tmp_path, supplies).on_battery is True


def _on_hid_bus(entry: Path, subsystem: str = "hid") -> None:
    (entry / "device").mkdir()
    (entry / "device" / "subsystem").symlink_to(f"../../../../bus/{subsystem}")


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
@pytest.mark.parametrize(
    "name", ["hid-00:11:22:33:44:55-battery", "hidpp_battery_0", "HID-046d:c52b-battery"]
)
def test_an_input_drivers_battery_with_no_scope_doesnt_count(tmp_path: Path, name: str) -> None:
    supplies = {name: {"type": "Battery", "status": "Discharging"}}

    assert _power(tmp_path, supplies) == DESKTOP


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_battery_on_the_hid_bus_with_no_scope_doesnt_count(tmp_path: Path) -> None:
    folder = power_supply(
        tmp_path / "power_supply",
        {"keyboard_battery": {"type": "Battery", "status": "Discharging"}},
    )
    _on_hid_bus(folder / "keyboard_battery")

    assert read_power(folder) == DESKTOP


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_laptops_own_battery_with_no_scope_still_counts(tmp_path: Path) -> None:
    folder = power_supply(tmp_path / "power_supply", ON_BATTERY)
    _on_hid_bus(folder / "BAT0", subsystem="acpi")

    assert read_power(folder) == Power(battery=True, on_battery=True)


def test_a_scope_of_system_wins_over_the_name(tmp_path: Path) -> None:
    supplies = {
        "hid-tablet-battery": {"type": "Battery", "scope": "System", "status": "Discharging"}
    }

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=True)


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_mouse_battery_doesnt_make_a_desktop_a_laptop(tmp_path: Path) -> None:
    supplies = {
        "hidpp_battery_0": {
            "type": "Battery", "scope": "Device", "status": "Discharging", "online": "1",
        },
        "ps-controller-battery-aa:bb:cc:dd:ee:ff": {
            "type": "Battery", "scope": "Device", "status": "Discharging",
        },
    }  # fmt: skip

    assert _power(tmp_path, supplies) == DESKTOP


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_a_mouse_battery_doesnt_hide_the_laptops_own(tmp_path: Path) -> None:
    supplies = {
        **ON_BATTERY,
        "hid-00:11:22:33:44:55-battery": {
            "type": "Battery", "scope": "Device", "status": "Charging",
        },
        "usb-headset": {"type": "USB", "scope": "Device", "online": "1"},
    }  # fmt: skip

    assert _power(tmp_path, supplies) == Power(battery=True, on_battery=True)


def test_a_ups_on_battery_doesnt_count(tmp_path: Path) -> None:
    supplies = {"ups0": {"type": "UPS", "online": "0", "status": "Discharging"}}

    assert _power(tmp_path, supplies) == DESKTOP


def test_a_ups_doesnt_change_a_laptops_answer(tmp_path: Path) -> None:
    ups_online = {"ups0": {"type": "UPS", "online": "1", "status": "Charging"}}

    assert _power(tmp_path / "a", {**ON_BATTERY, **ups_online}).on_battery is True
    ups_offline = {"ups0": {"type": "UPS", "online": "0", "status": "Discharging"}}
    assert _power(tmp_path / "b", {**PLUGGED_IN, **ups_offline}).on_battery is False


def test_an_empty_battery_bay_doesnt_count(tmp_path: Path) -> None:
    supplies = {**AC_OFFLINE, "BAT0": {"type": "Battery", "present": "0", "status": "Unknown"}}

    assert _power(tmp_path, supplies) == DESKTOP


@pytest.mark.posix_only  # see SYS_NAMES_NEED_POSIX
def test_any_charger_online_wins(tmp_path: Path) -> None:
    supplies = {
        **CHARGING,
        "ucsi-source-psy-USBC000:001": {"type": "USB", "online": "0"},
        **AC_ONLINE,
        "ucsi-source-psy-USBC000:002": {"type": "USB", "online": "0"},
    }

    assert _power(tmp_path, supplies).on_battery is False


def test_entries_that_cant_be_read_are_skipped(tmp_path: Path) -> None:
    folder = power_supply(tmp_path / "power_supply", ON_BATTERY)
    (folder / "broken").mkdir()  # no type file
    (folder / "odd").mkdir()
    (folder / "odd" / "type").mkdir()  # a folder where a file should be
    (folder / "stray-file").write_text("Battery\n")

    assert read_power(folder) == Power(battery=True, on_battery=True)


def test_an_unreadable_power_supply_folder_is_unknown(tmp_path: Path) -> None:
    assert read_power(tmp_path / "missing") == Power(battery=None, on_battery=None)
    (tmp_path / "file").write_text("")
    assert read_power(tmp_path / "file") == Power()


# --- The thread count ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cpus", "threads"), [
    (1, 1), (2, 1), (4, 2), (8, 4), (12, 6), (16, 8), (64, 8),
])  # fmt: skip
def test_the_usual_count_is_the_physical_cores_up_to_eight(cpus: int, threads: int) -> None:
    assert usual_threads(cpus) == threads


def test_plugged_in_with_plenty_of_memory_uses_the_usual_count() -> None:
    assert recommend(Machine(16, PLENTY, Power(True, False))) == Recommendation("kokoro", 8, 8)


def test_on_battery_halves_the_threads() -> None:
    choice = recommend(Machine(16, PLENTY, Power(True, True)))

    assert choice == Recommendation("kokoro", 4, 8, ("on battery",))


def test_little_memory_halves_the_threads() -> None:
    tight = Memory(round(3.7 * GIB), GIB)

    assert recommend(Machine(8, tight, DESKTOP)) == Recommendation("kokoro", 2, 4, (LOW_MEMORY,))


def test_on_battery_with_little_memory_halves_them_once() -> None:
    tight = Memory(4 * GIB, 2 * GIB)

    choice = recommend(Machine(16, tight, Power(True, True)))

    assert choice.threads == 4
    assert choice.fewer_because == ("on battery", LOW_MEMORY)


@pytest.mark.parametrize(("usual", "fewer"), [(1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (8, 4)])
def test_fewer_is_half_rounded_up(usual: int, fewer: int) -> None:
    choice = recommend(Machine(usual * 2, PLENTY, Power(True, True)))

    assert (choice.usual_threads, choice.threads) == (usual, fewer)


def test_no_reason_is_given_when_one_thread_cant_be_fewer() -> None:
    assert recommend(Machine(2, PLENTY, Power(True, True))).fewer_because == ()


def test_eight_gigabytes_isnt_low_memory() -> None:
    eight = Memory(round(7.6 * GIB), 4 * GIB)  # what an 8 GB machine reports

    assert recommend(Machine(16, eight, DESKTOP)).threads == 8
    assert recommend(Machine(16, Memory(LOW_MEMORY_BYTES, GIB), DESKTOP)).threads == 8
    assert recommend(Machine(16, Memory(LOW_MEMORY_BYTES - 1, GIB), DESKTOP)).threads == 4


def test_unknowns_never_mean_fewer_threads() -> None:
    assert recommend(Machine(16, Memory(), Power())).threads == 8
    assert recommend(Machine(16, PLENTY, Power(True, None))).threads == 8


# --- The low-memory note ----------------------------------------------------------------------


def test_warns_when_less_than_two_gigabytes_are_free() -> None:
    note = memory_note(Machine(8, Memory(4 * GIB, 1_200_000_000), DESKTOP))

    assert note == (
        "Only 1.2 GB of memory is free, and the voice needs about 1.8 GB while it works, so "
        "this computer may slow down a lot. Closing other programs frees memory."
    )


def test_no_warning_with_enough_free_or_when_unknown() -> None:
    assert memory_note(Machine(8, Memory(4 * GIB, MIN_FREE_BYTES), DESKTOP)) is None
    assert memory_note(Machine(8, PLENTY, DESKTOP)) is None
    assert memory_note(Machine(8, Memory(4 * GIB, None), DESKTOP)) is None


# --- The scan, end to end -----------------------------------------------------------------------


def test_scan_reads_the_given_files(tmp_path: Path) -> None:
    found = scan_machine(
        meminfo=meminfo(tmp_path / "meminfo", total_gib=8, available_gib=3),
        power_supply=power_supply(tmp_path / "power_supply", ON_BATTERY),
    )

    assert found.memory == Memory(8 * GIB, 3 * GIB)
    assert found.power == Power(battery=True, on_battery=True)
    assert found.cpus >= 1


def test_scan_never_raises_on_a_machine_with_nothing_to_read(tmp_path: Path) -> None:
    found = scan_machine(meminfo=tmp_path / "none", power_supply=tmp_path / "none")

    assert (found.memory, found.power) == (Memory(), Power())


# It imports the engine, which can't load on Windows until it moves to tomecast.oslayer.
@pytest.mark.posix_only
def test_the_engine_uses_the_scans_thread_count_and_rereads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.engines.audiocpp import default_threads

    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "plugged", supplies=PLUGGED_IN)
    assert default_threads() == 8

    pin_machine(monkeypatch, tmp_path / "unplugged", supplies=ON_BATTERY)
    assert default_threads() == 4

    pin_machine(monkeypatch, tmp_path / "small", total_gib=3.7, available_gib=1.5)
    assert default_threads() == 4


def test_cpu_count_is_at_least_one_here() -> None:
    assert machine.cpu_count() >= 1


def test_cpu_count_on_windows_is_the_systems_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert machine.cpu_count(platform="win32") == 6  # the branch Windows takes, on any system
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert machine.cpu_count(platform="win32") == 2


# --- Threads for llama.cpp on a busy computer ---------------------------------------------------


def _stat(times: Mapping[int, tuple[int, int]]) -> str:
    """A /proc/stat with each CPU's busy and idle ticks (the rest of its fields zero)."""
    lines = ["cpu  1 2 3 4 5 6 7 8 0 0"]
    for cpu, (busy, idle) in times.items():
        # user nice system idle iowait irq softirq steal guest guest_nice
        lines.append(f"cpu{cpu} {busy} 0 0 {idle} 0 0 0 0 0 0")
    return "\n".join([*lines, "intr 12345 0 0", "ctxt 999", "btime 1700000000"]) + "\n"


def _idle_between(
    tmp_path: Path,
    before: Mapping[int, tuple[int, int]],
    after: Mapping[int, tuple[int, int]],
    cpus: tuple[int, ...] = (0, 1, 2, 3),
) -> float | None:
    stat = tmp_path / "stat"
    stat.write_text(_stat(before))
    slept: list[float] = []

    def sleep(seconds: float) -> None:  # the CPUs work on while it waits
        slept.append(seconds)
        stat.write_text(_stat(after))

    idle = machine.idle_cpus(0.5, stat=stat, cpus=cpus, sleep=sleep)
    assert slept == [0.5]
    return idle


def test_idle_cpus_counts_the_idle_time_of_the_cpus_it_may_run_on(tmp_path: Path) -> None:
    before = {0: (100, 900), 1: (100, 900), 2: (100, 900), 3: (100, 900), 4: (0, 0)}
    # CPU 0 idle throughout, CPU 1 busy throughout, CPU 2 half and half, CPU 3 idle; CPU 4
    # busy too, but this process may not run there.
    after = {0: (100, 950), 1: (150, 900), 2: (125, 925), 3: (100, 950), 4: (50, 0)}
    assert _idle_between(tmp_path, before, after) == 2.5
    # Waiting for the disk counts as idle.
    stat = tmp_path / "stat"
    stat.write_text("cpu0 0 0 0 100 0 0 0 0 0 0\n")

    def sleep(seconds: float) -> None:
        stat.write_text("cpu0 0 0 0 120 30 0 0 0 0 0\n")

    assert machine.idle_cpus(stat=stat, cpus={0}, sleep=sleep) == 1.0


def test_idle_cpus_is_unknown_when_proc_stat_cant_be_read(tmp_path: Path) -> None:
    missing = tmp_path / "no-stat"
    assert machine.idle_cpus(stat=missing, cpus={0}, sleep=lambda seconds: None) is None
    garbled = tmp_path / "stat"
    garbled.write_text("cpu0 lots of ticks\n")
    assert machine.idle_cpus(stat=garbled, cpus={0}, sleep=lambda seconds: None) is None
    # Nothing counted (no time passed on any CPU): unknown, not "all busy".
    garbled.write_text(_stat({0: (5, 5)}))
    assert machine.idle_cpus(stat=garbled, cpus={0}, sleep=lambda seconds: None) is None


@pytest.mark.skipif(not Path("/proc/stat").exists(), reason="Linux's /proc/stat")
def test_idle_cpus_reads_this_computer() -> None:
    idle = machine.idle_cpus(0.05)
    assert idle is not None and 0 <= idle <= machine.cpu_count()


@pytest.mark.parametrize(
    ("usual", "idle", "threads"),
    [
        (8, None, 8),  # unknown: the usual count, as the scan picks it
        (8, 31.6, 8),  # an idle 32-thread desktop: never more than the usual count
        (8, 15.6, 8),  # 16 CPUs, nearly all idle
        (8, 12.0, 6),  # a few busy with other work: half the idle ones
        (8, 7.4, 3),
        (8, 0.3, 2),  # all busy: 2, which held up where 8 stalled
        (4, 7.8, 4),  # a laptop with 8 logical CPUs, idle
        (4, 5.0, 2),
        (2, 3.9, 2),
        (1, 0.0, 1),  # one thread is all the scan allows (a 2-CPU machine on battery)
    ],
)
def test_llama_cpp_gets_half_the_idle_cpus_from_2_up_to_the_usual_count(
    usual: int, idle: float | None, threads: int
) -> None:
    assert machine.model_threads(usual, idle) == threads
