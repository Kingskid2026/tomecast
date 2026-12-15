"""``DotGrid``: the sentence grid as one painted QML item.

A paint costs time in proportion to the dots it draws: each dot is one small picture of an
antialiased dot (a sprite) copied into place, not one subpath of a path the size of the book.
A new ``done`` repaints only the rows whose dots changed; everything else repaints in full.
"""

from __future__ import annotations

import math
from typing import Any, cast

from PySide6.QtCore import Property, QRect, QRectF, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QTransform
from PySide6.QtQml import qmlRegisterType
from PySide6.QtQuick import QQuickItem, QQuickPaintedItem

QML_URI = "TomecastNative"
_registered = False

# Antialiasing, and rounding a clip to whole pixels, reach at most 1.5 device pixels past a
# dot's edge: under 2 logical pixels at any screen scale of 1 or more.
REACH = 2.0
# Dots sit to a sixteenth of a device pixel, so a scale like 836/557 keeps them in place.
PHASES = 16
_DONE, _CURRENT, _WAIT = 0, 1, 2


class DotGrid(QQuickPaintedItem):
    """One dot per piece of text: done, the current one, and those still waiting."""

    totalChanged = Signal()
    doneChanged = Signal()
    columnsChanged = Signal()
    dotSizeChanged = Signal()
    gapChanged = Signal()
    doneColorChanged = Signal()
    currentColorChanged = Signal()
    waitColorChanged = Signal()
    completeChanged = Signal()
    descriptionChanged = Signal()

    def __init__(self, parent: QQuickItem | None = None) -> None:
        super().__init__(parent)
        self._total = 0
        self._done = 0
        self._columns = 70
        self._dot_size = 5.0
        self._gap = 3.0
        self._done_color = QColor("#F2F2F2")
        self._current_color = QColor("#F2F2F2")
        self._wait_color = QColor("#3A3A3C")
        self._complete = False
        # True until a paint covers the whole item. Qt merges update() and a later
        # update(rect) into just the rect, so while this is set a new done repaints it all.
        self._repaint_all = True
        self._device_size: tuple[int, int] | None = None  # of the image last painted on
        self._ratio = 0.0  # the window's screen scale when done last changed
        self._sprites: dict[tuple[int, int, int], QImage] = {}
        self._sprite_key: tuple[float, ...] = ()
        self._painted = 0  # dots drawn by the last paint, for tests
        self.setAntialiasing(True)
        self.windowChanged.connect(self._on_window_changed)
        self._resize()

    # -- geometry -----------------------------------------------------------------------------

    def rows(self) -> int:
        return math.ceil(self._total / self._columns) if self._total > 0 else 0

    def _resize(self) -> None:
        pitch = self._dot_size + self._gap
        rows = self.rows()
        cols = min(self._columns, self._total) if self._total > 0 else 0
        self.setImplicitWidth(max(0.0, cols * pitch - self._gap) if cols else 0.0)
        self.setImplicitHeight(max(0.0, rows * pitch - self._gap) if rows else 0.0)

    # -- properties ---------------------------------------------------------------------------

    def _get_total(self) -> int:
        return self._total

    def _set_total(self, value: int) -> None:
        value = max(0, value)
        if value != self._total:
            self._total = value
            self._resize()
            self._repaint_everything()
            self.totalChanged.emit()
            self.descriptionChanged.emit()

    def _get_done(self) -> int:
        return self._done

    def _set_done(self, value: int) -> None:
        value = max(0, value)
        if value != self._done:
            old, self._done = self._done, value
            self._repaint_dots(old, value)
            self.doneChanged.emit()
            self.descriptionChanged.emit()

    def _get_columns(self) -> int:
        return self._columns

    def _set_columns(self, value: int) -> None:
        value = max(1, value)
        if value != self._columns:
            self._columns = value
            self._resize()
            self._repaint_everything()
            self.columnsChanged.emit()

    def _get_dot_size(self) -> float:
        return self._dot_size

    def _set_dot_size(self, value: float) -> None:
        if value != self._dot_size:
            self._dot_size = value
            self._resize()
            self._repaint_everything()
            self.dotSizeChanged.emit()

    def _get_gap(self) -> float:
        return self._gap

    def _set_gap(self, value: float) -> None:
        if value != self._gap:
            self._gap = value
            self._resize()
            self._repaint_everything()
            self.gapChanged.emit()

    def _get_done_color(self) -> QColor:
        return self._done_color

    def _set_done_color(self, value: QColor) -> None:
        if value != self._done_color:
            self._done_color = QColor(value)
            self._repaint_everything()
            self.doneColorChanged.emit()

    def _get_current_color(self) -> QColor:
        return self._current_color

    def _set_current_color(self, value: QColor) -> None:
        if value != self._current_color:
            self._current_color = QColor(value)
            self._repaint_everything()
            self.currentColorChanged.emit()

    def _get_wait_color(self) -> QColor:
        return self._wait_color

    def _set_wait_color(self, value: QColor) -> None:
        if value != self._wait_color:
            self._wait_color = QColor(value)
            self._repaint_everything()
            self.waitColorChanged.emit()

    def _get_complete(self) -> bool:
        return self._complete

    def _set_complete(self, value: bool) -> None:
        if value != self._complete:
            self._complete = value
            self._repaint_everything()
            self.completeChanged.emit()

    def _get_description(self) -> str:
        return f"{self._done} of {self._total} pieces voiced"

    total = Property(int, _get_total, _set_total, notify=totalChanged)
    done = Property(int, _get_done, _set_done, notify=doneChanged)
    columns = Property(int, _get_columns, _set_columns, notify=columnsChanged)
    dotSize = Property(float, _get_dot_size, _set_dot_size, notify=dotSizeChanged)
    gap = Property(float, _get_gap, _set_gap, notify=gapChanged)
    doneColor = Property(QColor, _get_done_color, _set_done_color, notify=doneColorChanged)
    currentColor = Property(
        QColor, _get_current_color, _set_current_color, notify=currentColorChanged
    )
    waitColor = Property(QColor, _get_wait_color, _set_wait_color, notify=waitColorChanged)
    complete = Property(bool, _get_complete, _set_complete, notify=completeChanged)
    description = Property(str, _get_description, notify=descriptionChanged)

    # -- repainting --------------------------------------------------------------------------

    def _repaint_everything(self) -> None:
        self._repaint_all = True
        self.update()

    def _repaint_dots(self, old: int, new: int) -> None:
        """Repaint the rows whose dots changed when ``done`` went from ``old`` to ``new``."""
        total = self._total
        if self._complete or total <= 0:
            return  # every dot is done, or there are none, whatever done says
        first, last = min(old, new), min(max(old, new), total - 1)
        if first > last:
            return  # both at or past the end: every dot was done and still is
        window = self.window()
        ratio = window.effectiveDevicePixelRatio() if window is not None else 1.0
        if ratio != self._ratio:  # another screen scale: Qt makes a new texture
            self._ratio = ratio
            self._repaint_all = True
        if self._repaint_all:
            self.update()
            return
        pitch = self._dot_size + self._gap
        top = math.floor(first // self._columns * pitch - REACH)
        bottom = math.ceil(last // self._columns * pitch + self._dot_size + REACH)
        width = math.ceil(max(self.width(), self.implicitWidth()) + REACH)
        self.update(QRect(0, top, width, bottom - top))

    def geometryChange(self, newGeometry: QRectF | QRect, oldGeometry: QRectF | QRect) -> None:
        super().geometryChange(newGeometry, oldGeometry)
        if QRectF(newGeometry).size() != QRectF(oldGeometry).size() and not self._repaint_all:
            self._repaint_everything()  # Qt gives a resized item a new, empty texture

    @Slot()
    def _on_window_changed(self) -> None:
        self._repaint_everything()  # another window draws the item from scratch

    # -- painting -----------------------------------------------------------------------------

    def paint(self, painter: QPainter) -> None:
        clipped = painter.hasClipping()
        device = painter.device()
        size = (device.width(), device.height())
        if clipped and size != self._device_size:
            # A new image (Qt rebuilt the texture at another size), empty outside the clip:
            # paint all of it.
            painter.setClipping(False)
            clipped = False
        self._device_size = size
        if not clipped:
            self._repaint_all = False
        self._painted = 0
        total, columns = self._total, self._columns
        rows = self.rows()
        first_row, last_row, first_col, last_col = 0, rows - 1, 0, columns - 1
        if clipped:
            clip = painter.clipBoundingRect()
            first_row, last_row = self._meeting(clip.top(), clip.bottom(), rows)
            first_col, last_col = self._meeting(clip.left(), clip.right(), columns)
        if total <= 0 or first_row > last_row or first_col > last_col:
            return
        # QQuickPaintedItem paints with a scale (the screen's) and no rotation, so each dot
        # lands at a device position: whole pixels plus a sub-pixel phase, the same
        # place and size as an ellipse filled there.
        to_device = painter.deviceTransform()
        sx, sy, dx, dy = to_device.m11(), to_device.m22(), to_device.dx(), to_device.dy()
        self._check_sprites(sx, sy)
        sprites = self._sprites
        pitch = self._dot_size + self._gap
        xs = [_place(sx * (col * pitch) + dx) for col in range(first_col, last_col + 1)]
        done = total if self._complete else min(self._done, total)
        current = -1 if self._complete else done  # the piece being spoken (none past the end)
        ratio = device.devicePixelRatio()
        painter.save()
        painter.setWorldTransform(QTransform.fromScale(1 / ratio, 1 / ratio))  # device pixels
        painted = 0
        for row in range(first_row, last_row + 1):
            y, phase_y = _place(sy * (row * pitch) + dy)
            start = row * columns
            end = min(last_col + 1, total - start)  # the last row may be short
            split = min(max(done - start, first_col), end)  # done: first_col up to split
            for col in range(first_col, end):
                state = _DONE if col < split else _CURRENT if start + col == current else _WAIT
                x, phase_x = xs[col - first_col]
                key = (state, phase_x, phase_y)
                sprite = sprites.get(key)
                if sprite is None:
                    sprite = self._sprite(key, sx, sy)
                painter.drawImage(x, y, sprite)
            painted += max(0, end - first_col)
        painter.restore()
        self._painted = painted

    def _meeting(self, low: float, high: float, count: int) -> tuple[int, int]:
        """The first and last of ``count`` rows (or columns) whose dots may reach low to high."""
        size, pitch = self._dot_size, self._dot_size + self._gap
        if pitch <= 0:
            return 0, count - 1
        first = math.floor((low - size - REACH) / pitch) + 1
        last = math.ceil((high + REACH) / pitch) - 1
        return max(0, first), min(count - 1, last)

    def _check_sprites(self, sx: float, sy: float) -> None:
        """Forget the dot sprites if the dot size, a colour or the scale changed."""
        key = (
            self._dot_size,
            sx,
            sy,
            *(color.rgba() for color in (self._done_color, self._current_color, self._wait_color)),
        )
        if key != self._sprite_key:
            self._sprite_key = key
            self._sprites = {}

    def _sprite(self, key: tuple[int, int, int], sx: float, sy: float) -> QImage:
        """One antialiased dot in device pixels, its phase in sixteenths of a pixel."""
        state, phase_x, phase_y = key
        color = (self._done_color, self._current_color, self._wait_color)[state]
        size = self._dot_size
        x, y = phase_x / PHASES, phase_y / PHASES
        image = QImage(
            max(1, math.ceil(x + sx * size) + 1),
            max(1, math.ceil(y + sy * size) + 1),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setTransform(QTransform(sx, 0, 0, sy, x, y))
        path = QPainterPath()
        path.addEllipse(QRectF(0, 0, size, size))
        painter.fillPath(path, color)
        painter.end()
        self._sprites[key] = image
        return image


def _place(position: float) -> tuple[int, int]:
    """A device position as whole pixels and a phase in sixteenths of a pixel (0 to 15)."""
    whole = math.floor(position)
    phase = round((position - whole) * PHASES)
    if phase == PHASES:
        return whole + 1, 0
    return whole, phase


def register_types() -> None:
    """Register ``DotGrid`` under ``TomecastNative`` 1.0. Safe to call more than once."""
    global _registered
    if _registered:
        return
    # PySide6 6.12 wants a str name at runtime although its stubs say bytes.
    qmlRegisterType(DotGrid, QML_URI, 1, 0, cast(Any, "DotGrid"))
    _registered = True
