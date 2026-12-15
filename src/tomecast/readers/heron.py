"""Docling Heron, the page layout model, on ONNX Runtime (the optional ``layout`` extra).

Heron (``docling-project/docling-layout-heron``, IBM, Apache 2.0) is an RT-DETRv2 object
detector with a ResNet-50 backbone, 43M parameters, trained on DocLayNet and more. Tomecast
runs the official ONNX export (``docling-project/docling-layout-heron-onnx``, FP32, 171 MB):
it takes a 640 x 640 RGB picture of the page as bytes (0 to 255; the graph scales them) and
returns 300 boxes with a label and a score each, already sorted out from the model's queries.

The page is rendered straight to 640 x 640 by PDFium (stretched, as Docling's own resize
stretches it), and the boxes are mapped back to PDF coordinates with PDFium's own transform,
so rotated pages and odd crop boxes come out right. The model only looks at the picture, so
a scanned page with no text layer gets its boxes too. A page picture from elsewhere (an OCR
pass's own scan of the page) works as well: :meth:`HeronModel.detect_image` shrinks it to
640 x 640 itself and gives the boxes in the picture's pixels.

numpy and onnxruntime are imported only when a model is loaded, so the base install doesn't
need them: the ``layout`` extra adds them (``manifest.LAYOUT_ADDON.install_extra`` is the
command).
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2.raw as pdfium_c

from tomecast import downloads
from tomecast.readers.pdf_layout import _CONTAINERS, MODEL_LABELS, HeronLayout, Label, Region

SIZE = 640  # the model's input is SIZE x SIZE pixels
# Boxes less sure than this are ignored (their words still get read, as orphan text). Docling
# keeps boxes from 0.3 and then filters by label at about 0.45 to 0.5.
THRESHOLD = 0.5
THRESHOLDS = {Label.PAGE_HEADER: 0.45, Label.PAGE_FOOTER: 0.45, Label.SECTION_HEADER: 0.45}
DEFAULT_THREADS = 4


class LayoutUnavailable(RuntimeError):
    """The layout extra isn't installed, or the model file can't be loaded."""


def heron_layout(root: Path | None = None, *, threads: int = DEFAULT_THREADS) -> HeronLayout:
    """The AI layout pass with the pinned Heron model, for ``read_pdf(path, layout=...)``.

    The model must already be downloaded (``downloads.ensure(manifest.HERON_LAYOUT, root)``,
    after asking the user: it's 171 MB).

    Raises:
        LayoutUnavailable: if the extra isn't installed or the model isn't downloaded.
    """
    from tomecast import manifest

    root = root if root is not None else downloads.data_dir()
    if not downloads.is_installed(manifest.HERON_LAYOUT, root):
        raise LayoutUnavailable("The PDF layout model isn't downloaded yet")
    path = downloads.local_path(manifest.HERON_LAYOUT, root)
    return HeronLayout(HeronModel(path, threads=threads))


class HeronModel:
    """Docling Heron on ONNX Runtime's CPU backend: a :class:`~tomecast.readers.pdf_layout.
    Detector`."""

    def __init__(self, model: Path, *, threads: int = DEFAULT_THREADS) -> None:
        try:
            import numpy
            import onnxruntime
        except ImportError as error:
            from tomecast import manifest

            raise LayoutUnavailable(
                "The PDF layout add-on needs the 'layout' extra: "
                + manifest.LAYOUT_ADDON.install_extra
            ) from error
        self._np = numpy
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = onnxruntime.InferenceSession(
                str(model), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:  # onnxruntime raises its own exception types
            raise LayoutUnavailable(
                f"The layout model {model.name} can't be loaded: {error}"
            ) from error
        self._sizes = numpy.array([[SIZE, SIZE]], dtype=numpy.int64)

    def render(self, page: Any) -> Any:
        """The page as the model's input: uint8, shape (1, 3, SIZE, SIZE), RGB."""
        np = self._np
        bitmap = pdfium_c.FPDFBitmap_Create(SIZE, SIZE, 0)
        if not bitmap:
            raise MemoryError("PDFium couldn't make a bitmap")
        try:
            pdfium_c.FPDFBitmap_FillRect(bitmap, 0, 0, SIZE, SIZE, 0xFFFFFFFF)
            flags = pdfium_c.FPDF_ANNOT | pdfium_c.FPDF_REVERSE_BYTE_ORDER
            pdfium_c.FPDF_RenderPageBitmap(bitmap, page.raw, 0, 0, SIZE, SIZE, 0, flags)
            stride = int(pdfium_c.FPDFBitmap_GetStride(bitmap))
            buffer = ctypes.cast(
                pdfium_c.FPDFBitmap_GetBuffer(bitmap), ctypes.POINTER(ctypes.c_uint8)
            )
            pixels = np.ctypeslib.as_array(buffer, shape=(SIZE, stride)).copy()
        finally:
            pdfium_c.FPDFBitmap_Destroy(bitmap)
        rgb = pixels[:, : SIZE * 4].reshape(SIZE, SIZE, 4)[:, :, :3]
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]

    def run(self, pixels: Any) -> tuple[Any, Any, Any]:
        """The raw model output for a rendered page: labels, boxes (x0, y0, x1, y1 in
        pixels, y going down) and scores, 300 of each."""
        labels, boxes, scores = self._session.run(
            None, {"images": pixels, "orig_target_sizes": self._sizes}
        )
        return labels[0], boxes[0], scores[0]

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        """The confident boxes on a PDF page, in its coordinates. The page needs no text
        layer: a scanned page gets its boxes too."""
        labels, boxes, scores = self.run(self.render(page))
        return to_regions(page, labels, boxes, scores)

    def detect_image(self, pixels: Any) -> list[Region]:
        """The confident boxes on a picture of a page, such as an OCR pass's scan of it.

        ``pixels`` is a numpy array of uint8, height x width, grey or RGB (or RGBA, whose
        alpha is ignored), of any size. The boxes are in the picture's pixels, with y going up
        from its bottom edge as on a PDF page, so :func:`~tomecast.readers.pdf_layout.
        page_order` works on them unchanged. :func:`pixel_box` gives the rows and columns.
        """
        height, width = int(pixels.shape[0]), int(pixels.shape[1])
        labels, boxes, scores = self.run(shrink(pixels))
        return image_regions(width, height, labels, boxes, scores)


def shrink(pixels: Any) -> Any:
    """A page picture as the model's input: stretched to SIZE x SIZE, each new pixel the
    average of the area of the picture it covers, RGB, uint8, shape (1, 3, SIZE, SIZE).

    Raises:
        ValueError: if it isn't a grey, RGB or RGBA picture of uint8.
    """
    import numpy as np

    if pixels.dtype != np.uint8 or pixels.ndim not in (2, 3) or 0 in pixels.shape[:2]:
        raise ValueError("a page picture must be uint8, height x width (x 3 or 4)")
    if pixels.ndim == 3 and pixels.shape[2] not in (3, 4):
        raise ValueError("a page picture must be grey, RGB or RGBA")
    height, width = pixels.shape[:2]
    # Rows first, all channels at once (a picture's rows are contiguous), then columns.
    rows = _average(np.ascontiguousarray(pixels).reshape(height, -1), 0).reshape(SIZE, width, -1)
    channels = [_average(rows[:, :, i], 1) for i in range(min(3, rows.shape[2]))]
    shrunk = np.stack(channels * 3 if len(channels) == 1 else channels)
    return np.ascontiguousarray(np.clip(np.rint(shrunk), 0, 255).astype(np.uint8))[None]


def _average(values: Any, axis: int) -> Any:
    """``values`` (2-D) stretched to SIZE along ``axis``: each new value is the average of
    the stretch of old ones it covers, from running totals, so any size takes one pass."""
    import numpy as np

    count = values.shape[axis]
    step = count / SIZE
    edges = np.arange(SIZE + 1, dtype=np.float64) * step
    shape = list(values.shape)
    shape[axis] = count + 1
    # Running totals of uint8 are exact in float32 up to 65,793 pixels.
    totals = np.zeros(shape, dtype=np.float32 if count <= 65_000 else np.float64)
    np.cumsum(values, axis=axis, out=totals[1:] if axis == 0 else totals[:, 1:])
    low = np.minimum(np.floor(edges).astype(np.intp), count - 1)
    part_shape = [1, 1]
    part_shape[axis] = SIZE + 1
    part = (edges - low).astype(totals.dtype).reshape(part_shape)
    below = np.take(totals, low, axis=axis)
    at = below + part * (np.take(totals, low + 1, axis=axis) - below)
    return np.diff(at, axis=axis) / step


def to_regions(page: Any, labels: Any, boxes: Any, scores: Any) -> list[Region]:
    """The confident boxes, in PDF page coordinates."""
    return _regions(_device_to_page(page), labels, boxes, scores)


def image_regions(width: int, height: int, labels: Any, boxes: Any, scores: Any) -> list[Region]:
    """The confident boxes, in the pixels of a width x height picture, y going up."""

    def to_image(x: float, y: float) -> tuple[float, float]:
        return x * width / SIZE, height - y * height / SIZE

    return _regions(to_image, labels, boxes, scores)


def pixel_box(region: Region, width: int, height: int) -> tuple[int, int, int, int]:
    """A box from :meth:`HeronModel.detect_image` as the picture's columns and rows: (left,
    top, right, bottom), y going down, right and bottom exclusive, widened to whole pixels and
    kept inside the picture (for cropping: ``pixels[top:bottom, left:right]``)."""
    left = min(max(math.floor(region.x0), 0), width)
    right = min(max(math.ceil(region.x1), left), width)
    top = min(max(math.floor(height - region.y1), 0), height)
    bottom = min(max(math.ceil(height - region.y0), top), height)
    return left, top, right, bottom


def _regions(
    to_page: Callable[[float, float], tuple[float, float]], labels: Any, boxes: Any, scores: Any
) -> list[Region]:
    regions: list[Region] = []
    rows = zip(labels.tolist(), boxes.tolist(), scores.tolist(), strict=True)
    for label_index, box, score in rows:
        if not 0 <= label_index < len(MODEL_LABELS):
            continue
        label = MODEL_LABELS[label_index]
        if score < THRESHOLDS.get(label, THRESHOLD):
            continue
        ax, ay = to_page(box[0], box[1])
        bx, by = to_page(box[2], box[3])
        regions.append(
            Region(label, float(score), min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        )
    return _without_duplicates(regions)


def _device_to_page(page: Any) -> Callable[[float, float], tuple[float, float]]:
    """A function mapping a pixel of the SIZE x SIZE rendering to PDF page coordinates."""

    def point(x: int, y: int) -> tuple[float, float]:
        px, py = ctypes.c_double(), ctypes.c_double()
        pdfium_c.FPDF_DeviceToPage(page.raw, 0, 0, SIZE, SIZE, 0, x, y, px, py)
        return px.value, py.value

    ox, oy = point(0, 0)
    xx, xy = point(SIZE, 0)
    yx, yy = point(0, SIZE)

    def transform(x: float, y: float) -> tuple[float, float]:
        u, v = x / SIZE, y / SIZE
        return ox + u * (xx - ox) + v * (yx - ox), oy + u * (xy - oy) + v * (yy - oy)

    return transform


def iou(a: Region, b: Region) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a.area + b.area - inter)


def _without_duplicates(regions: list[Region], limit: float = 0.8) -> list[Region]:
    """Drop a box that's nearly the same as a more confident box of the same kind.

    Text-like boxes and container boxes (tables, pictures, indexes) never drop each other,
    so a confident wrong table box can't push out the text box over the same paragraph.
    The word-to-box step then picks the text-like box.
    """
    kept: list[Region] = []
    for region in sorted(regions, key=lambda r: -r.score):
        container = region.label in _CONTAINERS
        if all(
            iou(region, other) < limit or (other.label in _CONTAINERS) != container
            for other in kept
        ):
            kept.append(region)
    return kept
