"""Output sizes: screen resolutions and stretched-canvas prints.

Canvas sizes describe the *front face*. The print-ready file adds the wrapped
edges (depth + staple margin) on every side; see `canvas_print_layout`.
"""

from __future__ import annotations

from dataclasses import dataclass

CANVAS_DPI = 150      # standard for canvas printing
MAX_SIDE = 6000       # px; caps memory/time, so the largest canvases land a little under 150 DPI
STAPLE_MARGIN = 0.25  # in, extra beyond the depth so the wrap reaches the back of the frame
WRAPS = ("gallery", "mirror", "white", "black")
DEPTHS = (0.75, 1.5)  # in: standard / gallery-depth stretcher bars


@dataclass(frozen=True)
class Output:
    id: str
    label: str
    group: str
    size: tuple[int, int] | None             # front face in px; None = the photo's own frame
    inches: tuple[float, float] | None = None  # canvas prints only

    @property
    def aspect(self) -> float | None:
        return self.size[0] / self.size[1] if self.size else None

    def as_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "group": self.group,
                "size": self.size, "inches": self.inches, "aspect": self.aspect}


@dataclass(frozen=True)
class CanvasLayout:
    dpi: int
    front: tuple[int, int]   # px
    wrap_px: int             # px added on each side (0 when there is no wrap)

    @property
    def full(self) -> tuple[int, int]:
        return self.front[0] + 2 * self.wrap_px, self.front[1] + 2 * self.wrap_px


def canvas_print_layout(inches: tuple[float, float], depth: float, wrapped: bool = True) -> CanvasLayout:
    """Pixel layout of a print-ready canvas file: front face + wrapped edges."""
    w_in, h_in = inches
    wrap_in = depth + STAPLE_MARGIN if wrapped else 0.0
    dpi = min(CANVAS_DPI, int(MAX_SIDE / (max(w_in, h_in) + 2 * wrap_in)))
    return CanvasLayout(dpi, (round(w_in * dpi), round(h_in * dpi)), round(wrap_in * dpi))


def _canvas(w_in: float, h_in: float, group: str) -> Output:
    layout = canvas_print_layout((w_in, h_in), 0.0, wrapped=False)
    return Output(f"canvas-{w_in:g}x{h_in:g}", f'{w_in:g} × {h_in:g}" canvas', group, layout.front, (w_in, h_in))


_SCREEN = [
    Output("4k-landscape", "4K landscape 3840×2160", "Screen", (3840, 2160)),
    Output("qhd-landscape", "QHD landscape 2560×1440", "Screen", (2560, 1440)),
    Output("fhd-landscape", "Full HD 1920×1080", "Screen", (1920, 1080)),
    Output("4k-portrait", "4K portrait 2160×3840", "Screen", (2160, 3840)),
    Output("square", "Square 2160×2160", "Screen", (2160, 2160)),
    Output("insta-portrait", "Instagram portrait 2160×2700", "Screen", (2160, 2700)),
    Output("phone", "Phone wallpaper 1290×2796", "Screen", (1290, 2796)),
    Output("original", "Same shape as the photo", "Screen", None),
]
_PORTRAIT = [(8, 10), (11, 14), (12, 16), (16, 20), (18, 24), (20, 30), (24, 30), (24, 36), (30, 40), (36, 48), (40, 60)]
_SQUARE = [(12, 12), (16, 16), (20, 20), (24, 24), (30, 30), (36, 36)]
_ALL = (_SCREEN
        + [_canvas(w, h, "Canvas · portrait") for w, h in _PORTRAIT]
        + [_canvas(h, w, "Canvas · landscape") for w, h in _PORTRAIT]
        + [_canvas(w, h, "Canvas · square") for w, h in _SQUARE])
OUTPUTS: dict[str, Output] = {o.id: o for o in _ALL}
DEFAULT = "4k-landscape"
