"""Tests for DotGrid and the dot image provider."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath

from tomecast.gui import dotgrid
from tomecast.gui.dotgrid import DotGrid
from tomecast.gui.images import DotImageProvider, usable_cover

DONE = QColor("#00ff00")
CURRENT = QColor("#ff0000")
WAIT = QColor("#0000ff")


@pytest.fixture(scope="module")
def _app() -> QGuiApplication:
    return QGuiApplication.instance() or QGuiApplication([])  # type: ignore[return-value]


@pytest.fixture(autouse=True)
def app(_app: QGuiApplication) -> QGuiApplication:
    return _app


def make_grid(**values: object) -> DotGrid:
    grid = DotGrid()
    grid.setProperty("doneColor", DONE)
    grid.setProperty("currentColor", CURRENT)
    grid.setProperty("waitColor", WAIT)
    for name, value in values.items():
        grid.setProperty(name, value)
    return grid


def paint(grid: DotGrid) -> QImage:
    image = QImage(
        max(1, int(grid.implicitWidth())),
        max(1, int(grid.implicitHeight())),
        QImage.Format.Format_ARGB32,
    )
    image.fill(QColor("black"))
    painter = QPainter(image)
    grid.paint(painter)
    painter.end()
    return image


def centre(grid: DotGrid, index: int) -> tuple[int, int]:
    pitch = grid.property("dotSize") + grid.property("gap")
    row, col = divmod(index, grid.property("columns"))
    return int(col * pitch + grid.property("dotSize") / 2), int(
        row * pitch + grid.property("dotSize") / 2
    )


def colour_at(image: QImage, point: tuple[int, int]) -> str:
    return image.pixelColor(*point).name()


def test_defaults() -> None:
    grid = DotGrid()
    assert grid.property("total") == 0
    assert grid.property("done") == 0
    assert grid.property("columns") == 70
    assert grid.property("dotSize") == 5.0
    assert grid.property("gap") == 3.0
    assert grid.property("complete") is False
    assert isinstance(grid.property("doneColor"), QColor)
    assert grid.property("description") == "0 of 0 pieces voiced"


def test_notify_signals_fire_once_and_only_on_change() -> None:
    grid = DotGrid()
    seen: list[str] = []
    for name in (
        "total",
        "done",
        "columns",
        "dotSize",
        "gap",
        "doneColor",
        "currentColor",
        "waitColor",
        "complete",
        "description",
    ):
        getattr(grid, f"{name}Changed").connect(lambda n=name: seen.append(n))
    grid.setProperty("total", 100)
    grid.setProperty("total", 100)
    grid.setProperty("done", 4)
    grid.setProperty("columns", 10)
    grid.setProperty("dotSize", 4.0)
    grid.setProperty("gap", 2.0)
    grid.setProperty("doneColor", QColor("#123456"))
    grid.setProperty("doneColor", QColor("#123456"))
    grid.setProperty("currentColor", QColor("#654321"))
    grid.setProperty("waitColor", QColor("#111111"))
    grid.setProperty("complete", True)
    grid.setProperty("complete", True)
    assert seen == [
        "total",
        "description",
        "done",
        "description",
        "columns",
        "dotSize",
        "gap",
        "doneColor",
        "currentColor",
        "waitColor",
        "complete",
    ]
    assert grid.property("description") == "4 of 100 pieces voiced"


def test_implicit_size_follows_the_grid() -> None:
    grid = DotGrid()
    assert (grid.implicitWidth(), grid.implicitHeight()) == (0, 0)
    grid.setProperty("total", 1610)  # 70 columns by 23 rows, like Alice
    assert grid.implicitWidth() == 70 * 8 - 3
    assert grid.implicitHeight() == 23 * 8 - 3
    grid.setProperty("columns", 10)
    grid.setProperty("total", 25)
    grid.setProperty("dotSize", 4.0)
    grid.setProperty("gap", 1.0)
    assert grid.implicitWidth() == 10 * 5 - 1
    assert grid.implicitHeight() == 3 * 5 - 1
    grid.setProperty("total", 4)  # fewer dots than columns: a short row
    assert grid.implicitWidth() == 4 * 5 - 1


def test_update_only_when_a_property_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    grid = DotGrid()
    calls: list[int] = []
    monkeypatch.setattr(DotGrid, "update", lambda self, *a: calls.append(1))
    grid.setProperty("total", 10)
    assert len(calls) == 1
    grid.setProperty("total", 10)
    grid.setProperty("done", 0)
    assert len(calls) == 1
    grid.setProperty("done", 3)
    assert len(calls) == 2


def test_paint_colours_done_current_and_wait() -> None:
    grid = make_grid(total=30, done=12, columns=10)
    image = paint(grid)
    assert colour_at(image, centre(grid, 0)) == DONE.name()
    assert colour_at(image, centre(grid, 11)) == DONE.name()
    assert colour_at(image, centre(grid, 12)) == CURRENT.name()
    assert colour_at(image, centre(grid, 13)) == WAIT.name()
    assert colour_at(image, centre(grid, 29)) == WAIT.name()
    # The gap between dots is left clear.
    assert colour_at(image, (7, 2)) == "#000000"


def test_complete_paints_everything_done() -> None:
    grid = make_grid(total=30, done=12, columns=10, complete=True)
    image = paint(grid)
    for index in (0, 12, 13, 29):
        assert colour_at(image, centre(grid, index)) == DONE.name()


def test_done_past_total_is_all_done() -> None:
    grid = make_grid(total=5, done=99, columns=5)
    image = paint(grid)
    assert colour_at(image, centre(grid, 4)) == DONE.name()


# --- Paint cost (bug sweep window-GUI-02) -----------------------------------------------------
#
# The grid used to rebuild one path per colour holding every dot, on every repaint, and a new
# `done` repainted all of it: about 4.5 s per voiced piece for War and Peace's 35,500 pieces.


def reference_paint(grid: DotGrid, painter: QPainter) -> None:
    """The paint before the fix: its pictures are what the new paint must match."""
    total, columns = grid.property("total"), grid.property("columns")
    size, gap, complete = grid.property("dotSize"), grid.property("gap"), grid.property("complete")
    pitch = size + gap
    done = total if complete else min(grid.property("done"), total)
    paths = [QPainterPath(), QPainterPath(), QPainterPath()]
    for index in range(total):
        row, col = divmod(index, columns)
        state = 0 if index < done else 1 if index == done and not complete else 2
        paths[state].addEllipse(QRectF(col * pitch, row * pitch, size, size))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for path, name in zip(paths, ("doneColor", "currentColor", "waitColor"), strict=True):
        if not path.isEmpty():
            painter.fillPath(path, grid.property(name))


def render(
    grid: DotGrid,
    paint_with: Callable[[QPainter], None] | None = None,
    *,
    scale: float = 1.0,
    image: QImage | None = None,
    clip: QRect | None = None,
) -> QImage:
    """Paint as QQuickPaintedItem does: on a transparent image of device pixels, scaled to the
    screen, and for an update(rect) clipped to the rect, which is cleared first."""
    if image is None:
        image = QImage(
            math.ceil(grid.implicitWidth() * scale),
            math.ceil(grid.implicitHeight() * scale),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.scale(scale, scale)
    if clip is not None:
        painter.setClipRect(clip)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(clip, Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    (paint_with or grid.paint)(painter)
    painter.end()
    return image


def difference(a: QImage, b: QImage) -> int:
    """The biggest difference between two images in any pixel's channel (0: the same)."""
    assert a.size() == b.size()
    if a == b:
        return 0
    pixels_a, pixels_b = bytes(a.constBits()), bytes(b.constBits())
    return max(abs(x - y) for x, y in zip(pixels_a, pixels_b, strict=True))


def rows_reached(grid: DotGrid, rect: QRect) -> list[int]:
    """The rows with a dot inside ``rect``."""
    size = grid.property("dotSize")
    pitch = size + grid.property("gap")
    top, bottom = rect.y(), rect.y() + rect.height()
    return [row for row in range(grid.rows()) if top < row * pitch + size and row * pitch < bottom]


@pytest.mark.parametrize("scale", [1.0, 1.5])
@pytest.mark.parametrize(
    "values",
    [
        {"done": 0},
        {"done": 23},  # mid-row
        {"done": 46},  # the last dot is being spoken
        {"done": 99},  # past the end: all done
        {"done": 23, "complete": True},
    ],
)
def test_paint_matches_the_old_paint(scale: float, values: dict[str, object]) -> None:
    """Same places, sizes and colours as before, crisp in device pixels at 1x and 1.5x."""
    grid = make_grid(total=47, columns=10, currentColor=QColor("#FF6B35"), **values)

    new = render(grid, scale=scale)

    assert difference(new, render(grid, lambda p: reference_paint(grid, p), scale=scale)) <= 1


def test_dots_are_redrawn_for_a_new_colour_size_or_scale() -> None:
    grid = make_grid(total=47, columns=10, done=23)
    for change in ({}, {"doneColor": QColor("#FFD000")}, {"dotSize": 4.0}, {"waitColor": WAIT}):
        for name, value in change.items():
            grid.setProperty(name, value)
        for scale in (1.0, 1.5, 1.0):
            old = render(grid, lambda p: reference_paint(grid, p), scale=scale)
            assert difference(render(grid, scale=scale), old) <= 1, (change, scale)


@pytest.mark.parametrize("scale", [1.0, 1.5])
@pytest.mark.parametrize("done", [18_010, 17_989])  # mid-row, and the last dot of a row
def test_a_new_done_repaints_only_the_rows_that_changed(
    monkeypatch: pytest.MonkeyPatch, done: int, scale: float
) -> None:
    """A progress tick asks for at most two rows, and paints O(columns) dots for them."""
    grid = make_grid(total=37_000, done=done)
    image = render(grid, scale=scale)  # a whole paint, as when the converting screen shows
    assert grid._painted == 37_000
    requested: list[tuple[QRect, ...]] = []
    monkeypatch.setattr(DotGrid, "update", lambda self, *rect: requested.append(rect))

    grid.setProperty("done", done + 1)

    assert len(requested) == 1 and len(requested[0]) == 1
    rect = requested[0][0]
    assert 1 <= len(rows_reached(grid, rect)) <= 2
    render(grid, scale=scale, image=image, clip=rect)
    assert 0 < grid._painted <= 4 * grid.property("columns")
    assert image == render(grid, scale=scale)  # the same picture as painting it all again


def test_a_new_done_repaints_everything_until_a_whole_paint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qt merges update() then update(rect) into just the rect, so a tick that follows a
    change still waiting to be painted asks for everything."""
    requested: list[tuple[QRect, ...]] = []
    monkeypatch.setattr(DotGrid, "update", lambda self, *rect: requested.append(rect))
    grid = make_grid(total=100, columns=10)
    grid.setProperty("done", 1)
    assert requested[-1] == ()
    render(grid)
    grid.setProperty("done", 2)
    assert len(requested[-1]) == 1  # just a rect
    grid.setProperty("waitColor", QColor("#111111"))
    grid.setProperty("done", 3)
    assert requested[-2:] == [(), ()]
    render(grid)
    grid.setWidth(grid.width() + 8)  # Qt gives a resized item a new texture
    grid.setProperty("done", 4)
    assert requested[-2:] == [(), ()]


def test_done_changes_that_change_no_dot_repaint_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[tuple[QRect, ...]] = []
    grid = make_grid(total=100, columns=10, done=5, complete=True)
    render(grid)
    monkeypatch.setattr(DotGrid, "update", lambda self, *rect: requested.append(rect))
    grid.setProperty("done", 6)  # the done screen: every dot is done whatever done says
    grid.setProperty("complete", False)
    requested.clear()
    render(grid)
    grid.setProperty("done", 120)  # the last dot is done now...
    grid.setProperty("done", 130)  # ...and still is
    assert len(requested) == 1


def test_a_partial_paint_on_a_new_image_paints_everything() -> None:
    """If Qt rebuilds the texture (a new size) while only a rect is dirty, the rest isn't
    left empty."""
    grid = make_grid(total=300, columns=30, done=40)
    render(grid)
    fresh = render(grid, scale=1.5, clip=QRect(0, 0, 20, 10))
    assert grid._painted == 300
    assert fresh == render(grid, scale=1.5)


def test_paint_is_fast_for_a_long_book() -> None:
    grid = make_grid(total=37_000, done=18_000)  # War and Peace has about 35,500 pieces
    image = QImage(560, 4232, QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    start = time.perf_counter()
    grid.paint(painter)
    elapsed = time.perf_counter() - start
    painter.end()
    assert elapsed < 1.0  # generous, so a busy runner can't fail it (it was 4 to 5.5 s)


# The real scene graph (software backend, in its own process, so its QML engine can't
# disturb the window tests'): what's shown after each change equals a whole repaint.
SCENE = textwrap.dedent(
    """
    import json
    import sys
    from PySide6.QtCore import QCoreApplication, QUrl
    from PySide6.QtGui import QColor, QGuiApplication
    from PySide6.QtQuick import QQuickItem, QQuickView

    app = QGuiApplication([])
    from tomecast.gui import dotgrid

    dotgrid.register_types()
    view = QQuickView()
    view.setColor(QColor("black"))
    view.setSource(QUrl.fromLocalFile(sys.argv[1]))
    view.show()
    grid = view.rootObject().findChild(QQuickItem, "grid")


    def shown():
        for _ in range(3):
            QCoreApplication.processEvents()
        return view.grabWindow()


    def all_again():
        grid._repaint_everything()
        return shown()


    steps = {
        "a tick": lambda: grid.setProperty("done", 101),
        "a tick that starts a row": lambda: grid.setProperty("done", 140),
        "a tick backwards": lambda: grid.setProperty("done", 3),
        "a new colour, then a tick": lambda: (
            grid.setProperty("doneColor", QColor("#FFD000")),
            grid.setProperty("done", 50),
        ),
        "a tick, then a new width": lambda: (
            grid.setProperty("done", 51),
            grid.setWidth(grid.width() - 16),
        ),
        "a new width, then a tick": lambda: (
            grid.setWidth(grid.width() + 16),
            grid.setProperty("done", 52),
        ),
        "complete": lambda: grid.setProperty("complete", True),
    }
    shown()
    wrong, painted = [], {}
    for name, step in steps.items():
        step()
        picture, painted[name] = shown(), grid._painted
        if picture != all_again():
            wrong.append(name)
    print(json.dumps({"wrong": wrong, "painted": painted}))
    """
)

SCENE_QML = """
import QtQuick
import TomecastNative

Item {
    width: 600; height: 260
    DotGrid {
        objectName: "grid"
        x: 7; y: 5
        total: 2000; done: 100; columns: 70
        doneColor: "#F2F2F2"; currentColor: "#FF6B35"; waitColor: "#2A2A2E"
    }
}
"""


def test_the_scene_shows_what_a_whole_repaint_would(tmp_path: Path) -> None:
    script, qml = tmp_path / "scene.py", tmp_path / "scene.qml"
    script.write_text(SCENE)
    qml.write_text(SCENE_QML)
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "QT_QUICK_BACKEND": "software",
        "QT_QPA_PLATFORMTHEME": "",
    }

    done = subprocess.run(
        [sys.executable, str(script), str(qml)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["wrong"] == []
    # Ticks painted a few rows, not the grid's 2,000 dots (the first one paints it all,
    # as the screen's scale is new to it).
    assert result["painted"]["a tick that starts a row"] <= 4 * 70
    assert result["painted"]["a tick backwards"] <= 4 * 70
    assert result["painted"]["a new colour, then a tick"] == 2000


def test_register_types_is_idempotent() -> None:
    dotgrid.register_types()
    dotgrid.register_types()


def png_bytes(color: str = "#cccccc") -> bytes:
    image = QImage(60, 90, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    for x in range(30):
        for y in range(90):
            image.setPixelColor(x, y, QColor("#202020"))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, cast(Any, "PNG"))
    return bytes(data.data())


def test_provider_serves_the_cantoria_in_both_themes() -> None:
    provider = DotImageProvider()
    dark = provider.requestImage("cantoria/dark", QSize(), QSize())
    light = provider.requestImage("cantoria/light?3", QSize(), QSize())
    # The tests run at a 1x screen scale, so the default 240 px wide art is 240 screen pixels.
    assert dark.width() == 240 and dark.devicePixelRatio() == 1.0
    assert dark.height() == pytest.approx(358, abs=2)
    assert dark.pixelColor(0, 0).lightness() < 60
    assert light.size() == dark.size()


def test_provider_honours_requested_width_and_caches() -> None:
    provider = DotImageProvider()
    small = provider.requestImage("cantoria/dark", QSize(), QSize(120, 0))
    assert small.width() == 120  # Qt asks in screen pixels and gets exactly that
    again = provider.requestImage("cantoria/dark", QSize(), QSize(120, 0))
    assert again.cacheKey() == small.cacheKey()


def test_provider_serves_a_cover_once_set_and_forgets_it() -> None:
    provider = DotImageProvider()
    assert provider.requestImage("cover/dark", QSize(), QSize()).size() == QSize(1, 1)
    provider.set_cover(png_bytes())
    cover = provider.requestImage("cover/dark?1", QSize(), QSize(60, 0))
    assert cover.width() == 60
    assert cover.height() == 90
    provider.set_cover(png_bytes("#ffffff"))
    other = provider.requestImage("cover/dark?2", QSize(), QSize(60, 0))
    assert other.cacheKey() != cover.cacheKey()
    provider.set_cover(None)
    assert provider.requestImage("cover/light", QSize(), QSize()).size() == QSize(1, 1)
    provider.set_cover(b"not an image")
    assert provider.requestImage("cover/light", QSize(), QSize()).size() == QSize(1, 1)


@pytest.mark.parametrize("name", ["nope/dark", "cover", "cantoria/blue", "", "a/b/c"])
def test_provider_unknown_ids_are_transparent(name: str) -> None:
    image = DotImageProvider().requestImage(name, QSize(), QSize())
    assert image.size() == QSize(1, 1)
    assert image.pixelColor(0, 0).alpha() == 0


def sliver_png(width: int, height: int) -> bytes:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#cccccc"))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, cast(Any, "PNG"))
    return bytes(data.data())


@pytest.mark.parametrize("size", [(1, 4000), (4000, 1), (10, 41), (41, 10)])
def test_provider_treats_a_sliver_cover_as_no_cover(size: tuple[int, int]) -> None:
    provider = DotImageProvider()
    provider.set_cover(sliver_png(*size))
    assert provider.requestImage("cover/dark", QSize(), QSize(200, 0)).size() == QSize(1, 1)


def test_usable_cover_decodes_once_for_the_window_and_the_provider() -> None:
    """The window asks usable_cover whether there's a cover at all (bug sweep window-GUI-08),
    and gives the provider the image it decoded."""
    assert usable_cover(None) is None
    assert usable_cover(b"") is None
    assert usable_cover(b"\x89PNG\r\n\x1a\n" + b"garbage" * 50) is None  # damaged
    assert usable_cover(sliver_png(10, 60)) is None
    image = usable_cover(png_bytes())
    assert image is not None and image.size() == QSize(60, 90)
    provider = DotImageProvider()
    provider.set_cover(image)
    assert provider.requestImage("cover/dark", QSize(), QSize(60, 0)).size() == QSize(60, 90)
    sliver = QImage(10, 60, QImage.Format.Format_RGB32)
    provider.set_cover(sliver)  # an image is checked too
    assert provider.requestImage("cover/dark", QSize(), QSize(60, 0)).size() == QSize(1, 1)


def test_provider_keeps_covers_at_the_edge_of_the_allowed_shape() -> None:
    provider = DotImageProvider()
    provider.set_cover(sliver_png(10, 40))  # exactly 1:4
    assert provider.requestImage("cover/dark", QSize(), QSize(100, 0)).height() == 400


def test_provider_renders_outside_its_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow render must not block set_cover (which runs on the GUI thread)."""
    import threading

    from tomecast.gui import dots

    provider = DotImageProvider()
    provider.set_cover(png_bytes())
    entered, release = threading.Event(), threading.Event()
    real = dots.render_dots

    def slow(*args: Any, **kwargs: Any) -> QImage:
        entered.set()
        assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr("tomecast.gui.images.render_dots", slow)
    result: list[QImage] = []
    thread = threading.Thread(
        target=lambda: result.append(provider.requestImage("cover/dark", QSize(), QSize(60, 0)))
    )
    thread.start()
    try:
        assert entered.wait(10)
        done = threading.Event()

        def replace() -> None:
            provider.set_cover(png_bytes("#ffffff"))
            done.set()

        setter = threading.Thread(target=replace)
        setter.start()
        assert done.wait(2), "set_cover was blocked by a render in progress"
        setter.join()
    finally:
        release.set()
        thread.join()
    assert result and result[0].width() == 60
    # The render of the old cover was not cached for the new one.
    monkeypatch.setattr("tomecast.gui.images.render_dots", real)
    fresh = provider.requestImage("cover/dark", QSize(), QSize(60, 0))
    assert fresh.cacheKey() != result[0].cacheKey()
