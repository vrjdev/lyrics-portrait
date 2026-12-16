"""LyricArt server: upload a photo + lyrics, get back a lyric portrait.

    uvicorn server:app --reload
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError

from lyricart import fonts
import numpy as np

from lyricart.outputs import DEFAULT as DEFAULT_OUTPUT, DEPTHS, OUTPUTS, STAPLE_MARGIN, canvas_print_layout
from lyricart.render import NoFaceError, Options, render

MAX_UPLOAD = 20 * 1024 * 1024
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="LyricArt")
_render_slots = threading.Semaphore(2)  # renders are CPU/memory heavy


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    # Always revalidate, so browsers pick up a new version of the page instead of a stale copy.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/fonts")
def list_fonts() -> dict:
    """Font families installed on this machine (for the font dropdown)."""
    return {"default": fonts.DEFAULT, "fonts": fonts.available()}


@app.get("/api/outputs")
def list_outputs() -> dict:
    """Screen resolutions and wall-print sizes (for the size dropdown)."""
    return {"default": DEFAULT_OUTPUT, "outputs": [o.as_dict() for o in OUTPUTS.values()]}


async def _read(upload: UploadFile, what: str) -> bytes:
    data = await upload.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"{what} is larger than {MAX_UPLOAD // 2**20} MB")
    return data


def _parse_face_box(value: str) -> tuple[float, float, float, float]:
    try:
        x, y, w, h = (float(v) for v in value.split(","))
    except ValueError:
        raise HTTPException(400, "face_box must be 'x,y,w,h' as fractions of the image, e.g. 0.4,0.2,0.2,0.3")
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
        raise HTTPException(400, "face_box values must be fractions between 0 and 1")
    return x, y, w, h


def _wrap_edges(art: Image.Image, pad: int, wrap: str) -> Image.Image:
    """Add the canvas edges around the front face: mirrored strips or a solid colour."""
    a = np.asarray(art)
    if wrap == "mirror":
        out = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    else:
        colour = 255 if wrap == "white" else 0
        out = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=colour)
        if a.shape[2] == 4:  # transparent art: make the edge opaque
            out[..., 3][:pad], out[..., 3][-pad:], out[..., 3][:, :pad], out[..., 3][:, -pad:] = 255, 255, 255, 255
    return Image.fromarray(out, art.mode)


@app.post("/api/lyric-art", response_class=Response, responses={200: {"content": {"image/png": {}}}})
async def lyric_art(
    image: Annotated[UploadFile, File(description="The photo")],
    lyrics: Annotated[str, Form(description="Lyrics, one phrase per line works best")] = "",
    lyrics_file: Annotated[UploadFile | None, File(description="Lyrics as a .txt file")] = None,
    uppercase: Annotated[bool, Form()] = False,
    # output
    output: Annotated[str, Form(description="Size id from /api/outputs")] = DEFAULT_OUTPUT,
    quality: Annotated[str, Form(pattern="^(preview|full)$",
                                 description="preview = fast, scaled to preview_side; full = exact output pixels")] = "preview",
    preview_side: Annotated[int, Form(ge=600, le=3000)] = 1600,
    fill: Annotated[float, Form(ge=0.3, le=0.95, description="Face size: portrait height / canvas height")] = 0.72,
    # focus
    focus: Annotated[str, Form(pattern="^(head|shoulders|face|full)$",
                               description="head = head & hair down to the collar")] = "head",
    extend: Annotated[float, Form(ge=0, le=1, description="Below the collar: 0 = to where the shirt starts, 1 = shoulders")] = 0.0,
    extend_top: Annotated[float, Form(ge=0, le=1, description="Above the head: 0 = nothing, 1 = a tall stack of lyric lines")] = 0.0,
    face_box: Annotated[str, Form(description="Override detection: 'x,y,w,h' as fractions")] = "",
    remove_bg: Annotated[bool, Form(description="Remove the photo background (keep only the person)")] = True,
    # face tone
    contrast: Annotated[float, Form(ge=0.3, le=3)] = 1.2,
    brightness: Annotated[float, Form(ge=-0.5, le=0.5)] = 0.0,
    gamma: Annotated[float, Form(ge=0.3, le=3)] = 1.0,
    detail: Annotated[float, Form(ge=0, le=1.5, description="Facial detail boost")] = 0.6,
    # typography
    font: Annotated[str, Form(description="Font family id from /api/fonts")] = fonts.DEFAULT,
    lines: Annotated[int, Form(ge=12, le=120, description="Text lines across the head")] = 46,
    # look
    layers: Annotated[int, Form(ge=1, le=10, description="Shadow density (overlapping layers)")] = 5,
    trailing: Annotated[float, Form(ge=0, le=1, description="Trailing phrases")] = 0.45,
    ghost: Annotated[float, Form(ge=0, le=0.6, description="Photo ghost under text")] = 0.18,
    bleed: Annotated[float, Form(ge=0, le=1, description="Ink bleed")] = 0.5,
    spotlight: Annotated[float, Form(ge=0, le=1, description="Background spotlight")] = 1.0,
    background: Annotated[str, Form(description="Paper colour (hex/name) or 'transparent'")] = "#ebebeb",
    ink: Annotated[str, Form(description="Text colour")] = "#111111",
    seed: Annotated[int, Form(description="Layout variation (shuffle)")] = 7,
    caption: Annotated[str, Form(max_length=120, description="Optional text under the portrait")] = "",
    caption_font: Annotated[str, Form(description="Font family id for the caption")] = fonts.DEFAULT,
    caption_size: Annotated[float, Form(ge=0.5, le=2.5, description="Caption size, 1 = default")] = 1.0,
    caption_bold: Annotated[bool, Form()] = False,
    # canvas print file (quality=full on a canvas size)
    wrap: Annotated[str, Form(pattern="^(gallery|mirror|white|black)$",
                              description="Canvas edges: image wraps around, mirrored, or a solid white/black edge")] = "gallery",
    depth: Annotated[float, Form(description="Stretcher depth in inches: 0.75 or 1.5")] = 0.75,
):
    if output not in OUTPUTS:
        raise HTTPException(400, f"unknown output {output!r}; see /api/outputs")
    for f in (font, caption_font):
        if f not in fonts.FAMILIES:
            raise HTTPException(400, f"unknown font {f!r}; see /api/fonts")
    out_spec = OUTPUTS[output]
    if depth not in DEPTHS:
        raise HTTPException(400, f"depth must be one of {DEPTHS}")

    text = lyrics
    if lyrics_file is not None and lyrics_file.filename:
        try:
            text = (await _read(lyrics_file, "lyrics_file")).decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(400, "lyrics_file must be UTF-8 text")
    if not text.strip():
        raise HTTPException(400, "Provide lyrics (form field or lyrics_file)")

    raw = await _read(image, "image")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "image could not be read (use JPEG/PNG/WebP, under ~60 megapixels)")

    # Canvas print file: front face + wrapped edges at the canvas DPI.
    layout = canvas_print_layout(out_spec.inches, depth) if quality == "full" and out_spec.inches else None
    size, render_fill, edge_inset = out_spec.size, fill, 0
    if layout and wrap == "gallery":  # the art itself continues around the edges
        size = layout.full
        render_fill = fill * layout.front[1] / layout.full[1]  # same face size on the front
        edge_inset = layout.wrap_px                            # keep the caption on the front face
    elif layout:
        size = layout.front

    full_long = max(size) if size else 3840
    scale = 1.0 if quality == "full" else min(1.0, preview_side / full_long)
    opts = Options(
        size=size, max_side=3840, scale=scale, fill=render_fill,
        focus=focus, extend=extend, extend_top=extend_top, face_box=_parse_face_box(face_box) if face_box.strip() else None,
        remove_bg=remove_bg, contrast=contrast, brightness=brightness, gamma=gamma, detail=detail,
        font=font, lines=lines, uppercase=uppercase,
        layers=layers, trailing=trailing, ghost=ghost, bleed=bleed, spotlight=spotlight,
        background=background, ink=ink, seed=seed, edge_inset=edge_inset,
        caption=caption.strip() or None, caption_font=caption_font, caption_size=caption_size, caption_bold=caption_bold,
    )
    try:
        with _render_slots:
            result = render(img, text, opts)
    except NoFaceError as exc:
        raise HTTPException(422, str(exc))
    except ValueError as exc:  # bad colour, empty lyrics, ...
        raise HTTPException(400, str(exc))

    art = result.image
    headers: dict[str, str] = {}
    save_kw: dict = {}
    filename = f"lyric-art-{out_spec.id}.png"
    if quality == "full" and size and art.size != size:
        art = art.resize(size, Image.LANCZOS)  # land exactly on the advertised pixels
    if layout:
        if wrap != "gallery":
            art = _wrap_edges(art, layout.wrap_px, wrap)
        save_kw["dpi"] = (layout.dpi, layout.dpi)
        w_in, h_in = out_spec.inches
        headers["X-Print-DPI"] = str(layout.dpi)
        headers["X-Canvas"] = (f"front {w_in:g}x{h_in:g} in, {depth:g} in deep, {wrap} wrap "
                               f"{depth + STAPLE_MARGIN:g} in each side, {layout.dpi} DPI")
        filename = f"lyric-art-{out_spec.id}-{wrap}-wrap-{layout.dpi}dpi.png"

    buf = io.BytesIO()
    art.save(buf, format="PNG", **save_kw)
    headers["Content-Disposition"] = f'inline; filename="{filename}"'
    if result.face:  # lets a client reuse/adjust the detected box via face_box
        headers["X-Face-Box"] = json.dumps(result.face.as_list())
        headers["X-Face-Kind"] = result.face.kind
    return Response(buf.getvalue(), media_type="image/png", headers=headers)
