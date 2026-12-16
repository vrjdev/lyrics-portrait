"""Smoke tests. Needs network on first run (YuNet + rembg models are fetched once)."""

import io
import urllib.request

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lyricart.face import detect_face
from lyricart.render import Options, region_mask
from server import app

client = TestClient(app)
LYRICS = "\n".join(["placeholder words to typeset", "another line of the song", "and a third one here"] * 6)
PHOTO_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg"
FULL_BODY_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/messi5.jpg"
PLAIN = {"spotlight": 0, "ghost": 0, "trailing": 0, "background": "#ffffff", "ink": "#000000"}


@pytest.fixture(scope="module")
def portrait() -> bytes:
    return urllib.request.urlopen(PHOTO_URL, timeout=30).read()


@pytest.fixture(scope="module")
def full_body() -> bytes:
    return urllib.request.urlopen(FULL_BODY_URL, timeout=30).read()


def post(photo: bytes, **data):
    return client.post("/api/lyric-art", files={"image": ("p.jpg", photo, "image/jpeg")},
                       data={"lyrics": LYRICS, "preview_side": 800, **data})


def ink_bbox(content: bytes) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    g = np.asarray(Image.open(io.BytesIO(content)).convert("L"))
    ys, xs = np.nonzero(g < 200)
    return g, (xs.min(), ys.min(), xs.max(), ys.max())


def test_portrait_is_centred_and_corners_stay_paper(portrait):
    r = post(portrait, **PLAIN)
    assert r.status_code == 200 and r.headers["x-face-kind"] == "yunet"
    g, (x0, y0, x1, y1) = ink_bbox(r.content)
    h, w = g.shape
    assert (w, h) == (800, 450)  # 4K landscape preview
    assert g[: h // 6, : w // 6].min() == 255  # top-left corner: bare paper
    assert abs((x0 + x1) / 2 / w - 0.5) < 0.06 and abs((y0 + y1) / 2 / h - 0.5) < 0.06


def test_region_reaches_below_the_collar_when_extended(full_body):
    img = Image.open(io.BytesIO(full_body)).convert("RGB")
    face = detect_face(img)
    base = region_mask(img, face, Options(extend=0.0))
    extended = region_mask(img, face, Options(extend=1.0))
    assert extended.sum() > base.sum() * 1.1
    rows = np.nonzero(base.max(1) > 0.5)[0]
    chin = (face.y + face.h) * img.height
    assert rows.max() > chin  # the neck is included, not cut at the chin
    assert rows.max() < chin + 1.6 * face.h * img.height  # ...but not the whole body


def test_extend_above_the_head_stacks_lines_on_top(portrait):
    def top_quarter_density(**kw):
        g, (_, y0, _, y1) = ink_bbox(post(portrait, output="insta-portrait", **{**PLAIN, **kw}).content)
        return float((g[y0:y0 + (y1 - y0) // 4] < 128).mean())
    # Default: the top of the ink is dense hair. Extended: it is sparse lines of text.
    assert top_quarter_density(extend_top=1) < top_quarter_density(extend_top=0) * 0.5


def test_paper_ink_and_transparent(portrait):
    assert Image.open(io.BytesIO(post(portrait, background="transparent").content)).mode == "RGBA"
    img = Image.open(io.BytesIO(post(portrait, background="#102030", ink="#eeeeee", spotlight=0).content))
    assert img.getpixel((2, 2)) == (16, 32, 48)


def test_more_layers_means_more_ink(portrait):
    def ink(layers):
        g = np.asarray(Image.open(io.BytesIO(post(portrait, layers=layers, **PLAIN).content)).convert("L"))
        return float((255 - g.astype(np.float32)).mean())
    assert ink(6) > ink(1) * 1.2


def test_trailing_phrases_draw_outside_the_head(portrait):
    def left_ink(**kw):
        g = np.asarray(Image.open(io.BytesIO(post(portrait, **{**PLAIN, **kw}).content)).convert("L"))
        return int((g[:, : g.shape[1] // 4] < 128).sum())
    assert left_ink(trailing=1.0) > left_ink(trailing=0.0)


def test_sizes_and_canvas_print_files(portrait):
    square = Image.open(io.BytesIO(post(portrait, output="square").content))
    assert square.size == (800, 800)
    # 8x10 in canvas, 0.75 in deep: 1 in of wrap on every side at 150 DPI -> 10x12 in
    r = post(portrait, output="canvas-8x10", quality="full", wrap="mirror")
    img = Image.open(io.BytesIO(r.content))
    assert r.status_code == 200 and img.size == (1500, 1800)
    assert round(img.info["dpi"][0]) == 150 and "mirror wrap 1 in each side" in r.headers["x-canvas"]
    gallery = Image.open(io.BytesIO(post(portrait, output="canvas-8x10", quality="full", wrap="gallery").content))
    assert gallery.size == (1500, 1800)
    black = np.asarray(Image.open(io.BytesIO(
        post(portrait, output="canvas-8x10", quality="full", wrap="black", depth="1.5").content)).convert("L"))
    assert black.shape == (2024, 1724) and black[:, :262].max() == 0  # 1.75 in = 262 px black edge
    assert post(portrait, output="canvas-8x10", depth="2").status_code == 400


def test_fonts_and_outputs_endpoints(portrait):
    fonts = client.get("/api/fonts").json()
    assert fonts["fonts"] and fonts["default"] in [f["id"] for f in fonts["fonts"]]
    outputs = client.get("/api/outputs").json()["outputs"]
    assert any(o["inches"] for o in outputs) and any(o["id"] == "4k-landscape" for o in outputs)
    other = next(f["id"] for f in fonts["fonts"] if f["id"] != fonts["default"])
    assert post(portrait, font=other, uppercase="true").status_code == 200
    assert post(portrait, font="comic-sans-please").status_code == 400
    assert post(portrait, output="billboard").status_code == 400


def test_no_face_and_bad_input():
    blank = io.BytesIO(); Image.new("RGB", (400, 400), "gray").save(blank, "PNG")
    assert post(blank.getvalue()).status_code == 422
    assert client.post("/api/lyric-art", files={"image": ("x", b"junk")}, data={"lyrics": "a"}).status_code == 400


def test_canvas_sizes_listed():
    outputs = {o["id"]: o for o in client.get("/api/outputs").json()["outputs"]}
    assert outputs["canvas-24x36"]["inches"] == [24, 36] and outputs["canvas-36x24"]["group"] == "Canvas · landscape"
    assert any(o["group"] == "Canvas · square" for o in outputs.values())


def test_optional_caption_under_the_portrait(portrait):
    def footer_ink(**kw):
        g = np.asarray(Image.open(io.BytesIO(post(portrait, **{**PLAIN, **kw}).content)).convert("L"))
        return int((g[-g.shape[0] // 8:] < 160).sum())
    plain = footer_ink()
    assert footer_ink(caption="Summer Highway") > plain
    assert footer_ink(caption="Summer Highway", caption_size="2", caption_bold="true") > footer_ink(caption="Summer Highway")
    assert post(portrait, caption="hi", caption_font="nope").status_code == 400
