"""Render a photo as a lyric portrait, in the style of hand-made typographic portraits.

1. Region: the person's silhouette (rembg) from the top of the hair down to the
   collar (where the shirt starts), optionally extended over the shoulders, with
   an optional stack of lyric lines above the head.
2. Compose: that region is centred on a canvas of the chosen output size.
3. Tone: brightness / contrast / gamma + a facial-detail boost (local contrast).
4. Layers: N layers of continuous lyric lines, one font size, are printed over
   the region. Layer i is clipped *per pixel* to where the photo is darker than
   its threshold, so midtones get one layer and shadows get all N overlapping
   layers (near-solid black), while letters are cut cleanly along the face's
   tone edges - which is what keeps features crisp even with large text.
5. Trailing phrases: whole lyric lines run out of the silhouette on both sides,
   and a couple sit above the head.
6. Finish: paper colour with a soft spotlight, a faint photo ghost, ink bleed.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps
from skimage import exposure

from . import fonts
from .face import Face, detect_face
from .subject import subject_mask

Image.MAX_IMAGE_PIXELS = 60_000_000  # guard against decompression bombs
SUPERSAMPLE = 2   # text is drawn at 2x and downsampled for smooth glyphs
WORK_SIDE = 1600  # long side for the tone/region maps (upsampled to the output)


class NoFaceError(ValueError):
    """Raised when a face-based focus is used but no face could be found."""


@dataclass
class Options:
    # Output
    size: tuple[int, int] | None = (3840, 2160)  # final (w, h); None = photo's own frame
    max_side: int = 3840          # long side when size is None
    scale: float = 1.0            # preview scale (render smaller, same look)
    fill: float = 0.72            # face size: portrait height as a fraction of the canvas

    # Focus
    focus: str = "head"           # head (to the collar) | shoulders | face | full
    extend: float = 0.0           # below the collar: 0 = to where the shirt starts, 1 = shoulders
    extend_top: float = 0.0       # above the head: 0 = nothing, 1 = a tall stack of lyric lines
    face_box: tuple[float, float, float, float] | None = None  # manual x,y,w,h as fractions
    remove_bg: bool = True        # keep only the person (rembg); off = rounded head area

    # Face tone
    contrast: float = 1.2
    brightness: float = 0.0       # -0.5..0.5
    gamma: float = 1.0            # >1 darker midtones, <1 lighter
    detail: float = 0.6           # facial detail boost (local contrast) 0..1.5

    # Typography
    font: str = fonts.DEFAULT
    lines: int = 46               # text lines across the head (more = smaller text, finer detail)
    uppercase: bool = False

    # Look
    layers: int = 5               # shadow density: overlapping text layers
    trailing: float = 0.45        # lyric lines running off the silhouette 0..1
    ghost: float = 0.18           # faint photo under the text 0..0.6
    bleed: float = 0.5            # ink bleed 0..1
    spotlight: float = 1.0        # lighter paper behind the head 0..1
    background: str = "#ebebeb"   # paper colour, or "transparent"
    ink: str = "#111111"          # text colour
    seed: int = 7                 # layout variation ("shuffle")
    edge_inset: int = 0           # px at the edges that wrap around a canvas (kept clear of the caption)
    caption: str | None = None    # optional line of text under the portrait (title, names, a date…)
    caption_font: str = fonts.DEFAULT
    caption_size: float = 1.0     # 0.5..2.5, relative to the default caption size
    caption_bold: bool = False


@dataclass
class Result:
    image: Image.Image
    face: Face | None


# --------------------------------------------------------------------------- helpers

def parse_phrases(lyrics: str, uppercase: bool = False) -> list[str]:
    """One phrase per lyric line (that's how they trail off the portrait)."""
    phrases = [re.sub(r"\s+", " ", line).strip() for line in lyrics.replace("\r", "\n").split("\n")]
    phrases = [p for p in phrases if p]
    if not phrases:
        raise ValueError("lyrics are empty")
    return [p.upper() for p in phrases] if uppercase else phrases


def _parse_color(value: str) -> tuple[int, int, int]:
    try:
        return ImageColor.getrgb(value.strip())[:3]
    except ValueError as exc:
        raise ValueError(f"unrecognised colour {value!r}") from exc


def _flatten(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return img.convert("RGB")


def _resized(img: Image.Image, long_side: int) -> tuple[Image.Image, float]:
    s = min(1.0, long_side / max(img.size))
    if s >= 1.0:
        return img, 1.0
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS), s


# --------------------------------------------------------------------------- region

def _find_collar(rgb: np.ndarray, subj: np.ndarray, face_px: tuple[float, float, float, float]) -> float:
    """Row where the neck ends and the shirt starts.

    Primary signal: the skin of the neck stops (skin colour sampled from the face).
    Backup: the silhouette widens sharply into the shoulders. Whichever comes first
    wins, so long hair hiding the shoulders can't push the cut down the chest.
    """
    fx, fy, fw, fh = face_px
    H, W = subj.shape
    cx, chin = fx + fw / 2, fy + fh
    fallback = chin + 0.5 * fh
    y0, y1 = int(max(0, chin)), int(min(H, chin + 1.2 * fh))
    if y1 - y0 < 6:
        return fallback
    candidates = []

    # 1) skin of the neck running out
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    sx0, sx1 = int(max(0, fx + 0.3 * fw)), int(min(W, fx + 0.7 * fw))
    sy0, sy1 = int(max(0, fy + 0.55 * fh)), int(min(H, fy + 0.9 * fh))  # cheeks / mouth, below any glasses
    sample = lab[sy0:sy1, sx0:sx1][subj[sy0:sy1, sx0:sx1] > 0.5]
    if len(sample) > 20:
        sample = sample[sample[:, 0] >= np.median(sample[:, 0])]  # lit skin, not beard / shadow
        ref = np.median(sample, axis=0)
    # A black-and-white photo has no skin colour to follow: leave it to the silhouette.
    if len(sample) > 20 and np.hypot(ref[1] - 128, ref[2] - 128) >= 6:
        nx0, nx1 = int(max(0, cx - 1.0 * fw)), int(min(W, cx + 0.6 * fw))  # the neck sits under / behind the jaw
        strip = lab[y0:y1, nx0:nx1]
        # Compare colour (a, b) only and allow a wide lightness range: the neck is
        # usually in the jaw's shadow, much darker than the lit cheek we sampled.
        chroma = np.sqrt((strip[..., 1] - ref[1]) ** 2 + (strip[..., 2] - ref[2]) ** 2)
        # Same hue too: a red or brown shirt can sit close to skin in a/b but is redder.
        hue = np.arctan2(strip[..., 2] - 128, strip[..., 1] - 128)
        dhue = np.abs(np.angle(np.exp(1j * (hue - np.arctan2(ref[2] - 128, ref[1] - 128)))))
        lit = (strip[..., 0] > ref[0] * 0.25) & (strip[..., 0] < min(255.0, ref[0] * 1.35))
        skin = ((chroma < 12) & (dhue < np.radians(22)) & lit & (subj[y0:y1, nx0:nx1] > 0.5)).sum(1).astype(np.float32)
        skin = np.convolve(skin, np.ones(3) / 3, mode="same")
        top_part = skin[: max(2, int(0.55 * fh))]
        neck_peak, k = top_part.max(), int(top_part.argmax())
        if neck_peak >= 3:
            run = max(2, int(0.05 * fh))
            low = skin < 0.35 * neck_peak
            for j in range(k + 1, len(skin) - run):
                if low[j:j + run].all():
                    candidates.append(y0 + j)
                    break

    # 2) silhouette widening into the shoulders
    x0, x1 = int(max(0, cx - 2.4 * fw)), int(min(W, cx + 2.4 * fw))
    widths = (subj[y0:y1, x0:x1] > 0.5).sum(1).astype(np.float32)
    if widths.max() > 0:
        k = int(np.argmin(widths[: max(1, int(len(widths) * 0.6))]))  # narrowest: the neck
        for j in range(k + 1, len(widths)):
            if widths[j] > 1.7 * widths[k] + 0.3 * fw:
                candidates.append(y0 + j)
                break

    collar = min(candidates) if candidates else fallback
    return float(np.clip(collar, chin + 0.2 * fh, chin + 1.0 * fh))


def region_mask(img: Image.Image, face: Face | None, opts: Options) -> np.ndarray:
    """0..1 mask (img size) of where the lyrics go."""
    W, H = img.size
    subj = subject_mask(img) if opts.remove_bg else None
    if opts.focus == "full" or face is None:
        return subj if subj is not None else np.ones((H, W), np.float32)

    fx, fy, fw, fh = face.x * W, face.y * H, face.w * W, face.h * H
    cx, chin = fx + fw / 2, fy + fh
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

    if opts.focus == "face":  # tight: brows to chin
        rx, ry = fw * 0.62, fh * 0.68
        r = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - (fy + fh * 0.48)) / ry) ** 2)
        base = np.clip((1.0 - r) / 0.08 + 0.5, 0, 1)
    else:
        extend = opts.extend + (1.0 if opts.focus == "shoulders" else 0.0)
        collar = (_find_collar(np.asarray(img.convert("RGB")), subj, (fx, fy, fw, fh))
                  if subj is not None else chin + 0.5 * fh)
        bottom = collar + extend * 1.4 * fh  # default: stop at the collar; the slider reaches further
        top = fy - 1.4 * fh                              # room for hair / a hat
        # Ragged bottom edge (rows of text end unevenly), not a ruler-straight cut.
        rng = np.random.default_rng(opts.seed)
        wobble = cv2.resize(rng.random((1, 24)).astype(np.float32), (W, 1), interpolation=cv2.INTER_CUBIC)[0]
        bottom_x = bottom - wobble * 0.12 * fh  # ragged, but never below the collar line
        fade_v = np.clip((bottom_x[None, :] - ys) / (0.1 * fh), 0, 1) * np.clip((ys - top) / (0.1 * fh), 0, 1)
        # Generous, soft sideways limit: the cut-out already removes the background;
        # this only drops arms / other people far from the head (keeps wide hat brims).
        half_w = fw * (2.1 + 1.2 * extend)
        fade_h = np.clip((half_w - np.abs(xs - cx)) / (0.6 * fw), 0, 1) ** 1.5
        base = fade_v * fade_h
        if subj is None:  # no cut-out: soften the box into a rounded head shape
            ry = (bottom - top) / 2
            r = np.sqrt(((xs - cx) / half_w) ** 2 + ((ys - (top + ry)) / ry) ** 2)
            base = base * np.clip((1.0 - r) / 0.1 + 0.5, 0, 1)
    return (base * subj if subj is not None else base).astype(np.float32)


# --------------------------------------------------------------------------- composition

ABOVE_MAX = 0.6  # extend_top=1: the stack above the head is this fraction of the head's height


def _above_room(opts: Options) -> float:
    return ABOVE_MAX * min(max(opts.extend_top, 0.0), 1.0) if opts.focus != "full" else 0.0

Box = tuple[float, float, float, float]


def _compose(img: Image.Image, face: Face | None, opts: Options,
             aspect: float) -> tuple[Image.Image, Face | None, Box]:
    """Cut a stage of the output's aspect, centred on the region the lyrics will cover.

    Also returns where the photo itself sits on the stage (fractions), so the
    lyrics can be feathered where the photo ends inside the canvas.
    """
    W, H = img.size
    if face is None:  # whole photo: letterbox onto blank paper, never stretch
        cw, ch = (W, round(W / aspect)) if W / H > aspect else (round(H * aspect), H)
        stage = Image.new("RGB", (cw, ch), "white")
        ox, oy = (cw - W) // 2, (ch - H) // 2
        stage.paste(img, (ox, oy))
        return stage, None, (ox / cw, oy / ch, (ox + W) / cw, (oy + H) / ch)

    small, s = _resized(img, 1024)
    region = region_mask(small, face, opts)
    ys, xs = np.where(region > 0.3)
    if xs.size == 0:
        raise NoFaceError("Could not find the person around the detected face; try turning off 'Remove photo background'.")
    x0, x1 = xs.min() / s, (xs.max() + 1) / s
    y0, y1 = ys.min() / s, (ys.max() + 1) / s
    y0 -= _above_room(opts) * (y1 - y0)  # room for the lines stacked above the head
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    fill = min(max(opts.fill, 0.2), 0.98)
    ch = (y1 - y0) / fill
    cw = ch * aspect
    side_fill = min(0.6, fill * 0.85)  # keep side room for the trailing phrases
    if (x1 - x0) > cw * side_fill:
        cw = (x1 - x0) / side_fill
        ch = cw / aspect
    left, top = cx - cw / 2, cy - ch / 2
    stage = Image.new("RGB", (max(1, round(cw)), max(1, round(ch))), "white")
    box = (max(0, round(left)), max(0, round(top)), min(W, round(left + cw)), min(H, round(top + ch)))
    if box[2] > box[0] and box[3] > box[1]:
        stage.paste(img.crop(box), (box[0] - round(left), box[1] - round(top)))
    staged = Face((face.x * W - left) / cw, (face.y * H - top) / ch, face.w * W / cw, face.h * H / ch, face.kind)
    content = ((box[0] - left) / cw, (box[1] - top) / ch, (box[2] - left) / cw, (box[3] - top) / ch)
    return stage, staged, content


def _photo_edge_fade(size: tuple[int, int], content: Box, width: float, seed: int) -> np.ndarray:
    """Ragged fade where the photo stops *inside* the canvas (a hat brim or shoulder
    cut off by the original frame would otherwise end in a ruler-straight line)."""
    W, H = size
    x0, y0, x1, y1 = content[0] * W, content[1] * H, content[2] * W, content[3] * H
    rng = np.random.default_rng(seed + 1)

    def wobble(n: int) -> np.ndarray:
        return cv2.resize(rng.random((1, 20)).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC)[0] * width

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    fade = np.ones((H, W), np.float32)
    if x0 > 1:
        fade *= np.clip((xs - x0 - wobble(H)[:, None]) / (0.3 * width), 0, 1)
    if x1 < W - 1:
        fade *= np.clip((x1 - xs - wobble(H)[:, None]) / (0.3 * width), 0, 1)
    if y0 > 1:
        fade *= np.clip((ys - y0 - wobble(W)[None, :]) / (0.3 * width), 0, 1)
    if y1 < H - 1:
        fade *= np.clip((y1 - ys - wobble(W)[None, :]) / (0.3 * width), 0, 1)
    return fade


# --------------------------------------------------------------------------- tone

def tone_map(img: Image.Image, region: np.ndarray, opts: Options) -> np.ndarray:
    """0..1 darkness (1 = deepest shadow), measured inside the region."""
    side = max(img.size)
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), side / 2000)
    inside = region > 0.5 if (region > 0.5).any() else np.ones(g.shape, bool)
    lo, hi = np.percentile(g[inside], [1, 99])
    g = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1)

    if opts.detail > 0:  # facial detail: local contrast (CLAHE) + unsharp, so eyes/lips separate
        d = min(opts.detail, 1.5)
        clahe = exposure.equalize_adapthist(g, kernel_size=max(8, side // 10), clip_limit=0.012 * (1 + d))
        mix = min(d, 1.0) * 0.6
        g = (1 - mix) * g + mix * clahe.astype(np.float32)
        blur = cv2.GaussianBlur(g, (0, 0), side / 120)
        g = np.clip(g + d * 0.8 * (g - blur), 0, 1)

    g = np.clip(g + opts.brightness, 0, 1)
    g = np.clip((g - 0.5) * opts.contrast + 0.5, 0, 1)
    g = g ** max(opts.gamma, 0.05)
    return (1.0 - g).astype(np.float32)


# --------------------------------------------------------------------------- lettering

class _Lyrics:
    """Endless stream of lyric text; rows start at word boundaries."""

    def __init__(self, phrases: list[str], rng: random.Random):
        self.text = "  ".join(phrases) + "  "
        self.pos = rng.randrange(len(self.text))

    def take(self, n_chars: int) -> str:
        t, n = self.text, len(self.text)
        while t[self.pos % n] == " ":
            self.pos += 1
        out = []
        need = n_chars
        while need > 0:
            i = self.pos % n
            chunk = t[i:i + need]
            out.append(chunk)
            self.pos += len(chunk)
            need -= len(chunk)
        while t[self.pos % n] != " ":  # finish the word, so the next row starts cleanly
            out.append(t[self.pos % n])
            self.pos += 1
        return "".join(out)


def _text_layer(bbox: tuple[int, int, int, int], font, pitch: float, lyrics: _Lyrics,
                dx: float, dy: float, avg_char: float) -> np.ndarray:
    """One full layer of lyric lines over the bbox, returned at output resolution (0..1)."""
    x0, y0, x1, y1 = bbox
    w, h = (x1 - x0) * SUPERSAMPLE, (y1 - y0) * SUPERSAMPLE
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    pitch_ss = pitch * SUPERSAMPLE
    n_chars = int((x1 - x0 - dx) / max(avg_char, 0.5)) + 8
    y = dy * SUPERSAMPLE - pitch_ss
    while y < h:
        draw.text((dx * SUPERSAMPLE, y), lyrics.take(n_chars), font=font, fill=255)
        y += pitch_ss
    small = canvas.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    return np.asarray(small, dtype=np.float32) / 255.0


def render(img: Image.Image, lyrics: str, opts: Options | None = None) -> Result:
    opts = opts or Options()
    phrases = parse_phrases(lyrics, opts.uppercase)
    rng = random.Random(opts.seed)
    bg_transparent = opts.background.strip().lower() == "transparent"
    ink_rgb = np.array(_parse_color(opts.ink), np.float32)
    bg_rgb = np.array((255, 255, 255) if bg_transparent else _parse_color(opts.background), np.float32)
    if opts.focus not in ("head", "shoulders", "face", "full"):
        raise ValueError("focus must be head, shoulders, face or full")

    img = _flatten(img)

    # --- face -----------------------------------------------------------------
    face: Face | None = None
    if opts.focus != "full":
        face = Face(*opts.face_box, kind="manual") if opts.face_box else detect_face(img)
        if face is None:
            raise NoFaceError("No face detected. Draw a face box (x,y,w,h fractions) or choose 'Whole photo'.")
    detected = face

    # --- compose on the output canvas -----------------------------------------
    if opts.size:
        out_w, out_h = opts.size
    else:
        k = opts.max_side / max(img.size)
        out_w, out_h = round(img.width * k), round(img.height * k)
    stage, face, content = _compose(img, face, opts, out_w / out_h)
    W = max(1, round(out_w * opts.scale))
    H = max(1, round(out_h * opts.scale))

    # tone + region at a working resolution, then upsampled (keeps big outputs fast)
    work, _ = _resized(stage, WORK_SIDE)
    region_w = region_mask(work, face, opts)
    edge_w = (face.h * work.height * 0.35) if face else max(work.size) * 0.04
    region_w = region_w * _photo_edge_fade(work.size, content, edge_w, opts.seed)
    region_w = cv2.GaussianBlur(region_w, (0, 0), max(work.size) / 1600)
    tone_w = tone_map(work, region_w, opts)
    region = cv2.resize(region_w, (W, H), interpolation=cv2.INTER_LINEAR)
    tone = cv2.resize(tone_w, (W, H), interpolation=cv2.INTER_LINEAR) * region

    ys, xs = np.where(region > 0.02)
    if xs.size == 0:
        raise NoFaceError("Nothing to draw: the subject cut-out came back empty.")
    pad = 4
    bbox = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(W, int(xs.max()) + pad + 1), min(H, int(ys.max()) + pad + 1))
    bx0, by0, bx1, by1 = bbox

    # --- type size: N lines across the head --------------------------------------
    head_h = (by1 - by0) if face is None else min(by1 - by0, face.h * H * 2.6)
    pitch = max(4.0, head_h / max(opts.lines, 8))
    font = fonts.load(fonts.resolve(opts.font)[0], max(6, round(pitch * 0.95 * SUPERSAMPLE)))
    sample = " ".join(phrases)[:400]
    avg_char = font.getlength(sample) / len(sample) / SUPERSAMPLE
    stream = _Lyrics(phrases, rng)

    # --- overlapping layers, each clipped by tone ---------------------------------
    n = max(1, min(int(opts.layers), 10))
    t_lo, t_hi = 0.15, 0.90  # brightest skin stays bare paper
    sub_tone = tone[by0:by1, bx0:bx1]
    keep = np.ones_like(sub_tone)  # product of (1 - layer alpha): how much paper survives
    for i in range(n):
        t = t_lo + (t_hi - t_lo) * (i / (n - 1) if n > 1 else 0.0)
        dy = 0.0 if i == 0 else rng.uniform(-0.45, 0.45) * pitch
        dx = -rng.uniform(0, 4) * pitch
        layer = _text_layer(bbox, font, pitch, stream, dx, dy, avg_char)
        clip = np.clip((sub_tone - t) / 0.05 + 0.5, 0, 1)  # per pixel: only where darker than t
        keep *= 1.0 - layer * clip
    ink = np.zeros((H, W), np.float32)
    ink[by0:by1, bx0:bx1] = 1.0 - keep

    # --- trailing phrases: whole lyric lines running off the silhouette ----------
    if opts.trailing > 0 and face is not None:
        trail = Image.new("L", (W * SUPERSAMPLE, H * SUPERSAMPLE), 0)
        draw = ImageDraw.Draw(trail)
        margin = pitch * 1.5
        p_idx = rng.randrange(len(phrases))

        def next_phrase() -> str:
            nonlocal p_idx
            p_idx += 1
            return phrases[p_idx % len(phrases)]

        # On the side the face looks toward, lines start at the profile edge instead of
        # running deep into it, so they never print over the eyes/nose/lips.
        face_cx = (face.x + face.w / 2) * W
        face_side = 1 if face_cx > (bx0 + bx1) / 2 else 0
        y = by0 + max(pitch * rng.uniform(0.5, 2.0), 0.12 * (by1 - by0))  # not at the crown: above the head is extend_top's
        while y < by1 - pitch:
            inside = np.flatnonzero(region[min(H - 1, int(y + pitch / 2))] > 0.5)
            if inside.size:
                for side in (0, 1):
                    if rng.random() >= opts.trailing:
                        continue
                    phrase = next_phrase()
                    pw = font.getlength(phrase) / SUPERSAMPLE
                    deep = (0.0, 0.08) if side == face_side else (0.12, 0.45)
                    overlap = pw * rng.uniform(*deep)  # part of the line disappears into the head
                    x = inside[0] + overlap - pw if side == 0 else inside[-1] - overlap
                    if x < margin or x + pw > W - margin:
                        continue
                    draw.text((x * SUPERSAMPLE, y * SUPERSAMPLE), phrase, font=font, fill=255)
            y += pitch * rng.uniform(1.4, 2.8)
        trail_a = np.asarray(trail.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
        ink = 1.0 - (1.0 - ink) * (1.0 - trail_a)

    # --- above the head (only via extend_top): whole lyric lines, narrowing upward ----
    if opts.extend_top > 0 and face is not None:
        above = Image.new("L", (W * SUPERSAMPLE, H * SUPERSAMPLE), 0)
        draw = ImageDraw.Draw(above)
        margin, step = pitch * 1.5, pitch * 1.45
        rows = max(1, int(_above_room(opts) * (by1 - by0) / step))
        cx, head_w = (bx0 + bx1) / 2, bx1 - bx0
        p_idx = rng.randrange(len(phrases))
        for k in range(rows):
            yy = by0 - pitch * 1.6 - step * k
            if yy < margin:
                break
            target = head_w * (0.85 - 0.4 * k / max(rows - 1, 1)) * rng.uniform(0.85, 1.1)
            line = ""
            while True:  # whole phrases until the line reaches its width
                p_idx += 1
                nxt = phrases[p_idx % len(phrases)]
                cand = f"{line}  {nxt}" if line else nxt
                if line and font.getlength(cand) / SUPERSAMPLE > target:
                    break
                line = cand
                if font.getlength(line) / SUPERSAMPLE >= target * 0.8:
                    break
            pw = min(font.getlength(line) / SUPERSAMPLE, W - 2 * margin)
            x = min(max(cx - pw / 2 + rng.uniform(-1, 1) * pitch, margin), W - margin - pw)
            draw.text((x * SUPERSAMPLE, yy * SUPERSAMPLE), line, font=font, fill=255)
        above_a = np.asarray(above.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
        ink = 1.0 - (1.0 - ink) * (1.0 - above_a)

    # --- ink bleed --------------------------------------------------------------
    if opts.bleed > 0:
        sigma = 0.3 + opts.bleed * pitch * 0.045
        ink = np.clip(cv2.GaussianBlur(ink, (0, 0), sigma) * (1.0 + 0.6 * opts.bleed), 0, 1)

    # --- optional caption, centred at the bottom (crisp, no bleed) ------------------
    if opts.caption:
        ink = _draw_caption(ink, opts, round(opts.edge_inset * opts.scale))

    # --- composite ----------------------------------------------------------------
    if bg_transparent:
        rgba = np.dstack([np.broadcast_to(ink_rgb, (H, W, 3)), ink[..., None] * 255.0])
        return Result(Image.fromarray(np.clip(rgba + 0.5, 0, 255).astype(np.uint8), "RGBA"), detected)

    paper = np.broadcast_to(bg_rgb, (H, W, 3)).astype(np.float32).copy()
    if opts.spotlight > 0:  # softly lit centre, slightly darker corners
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
        light = opts.spotlight * 0.22 * (1 - r) ** 2
        dark = opts.spotlight * 0.10 * r ** 2
        paper += (255.0 - paper) * light[..., None] - paper * dark[..., None]
    if opts.ghost > 0:  # faint photo under the text
        g = (opts.ghost * 0.7 * tone)[..., None]
        paper = paper * (1 - g) + ink_rgb * g
    out = paper * (1 - ink[..., None]) + ink_rgb * ink[..., None]
    return Result(Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB"), detected)


def _draw_caption(ink: np.ndarray, opts: Options, inset: int = 0) -> np.ndarray:
    """The caption, centred near the bottom under the portrait. `inset` keeps it on the
    front face of a canvas whose edges wrap around."""
    full_h, W = ink.shape
    H = full_h - inset              # bottom of the visible face
    face_w = W - 2 * inset
    spec = fonts.resolve(opts.caption_font)[1 if opts.caption_bold else 0]
    size = max(10, round(min(face_w, H - inset) * 0.03 * min(max(opts.caption_size, 0.3), 3.0)))
    font = fonts.load(spec, size * SUPERSAMPLE)
    width = font.getlength(opts.caption) / SUPERSAMPLE
    if width > face_w * 0.9:  # long text: shrink to fit the width
        size = max(8, int(size * face_w * 0.9 / width))
        font = fonts.load(spec, size * SUPERSAMPLE)
    line_h = round(size * 1.6)
    top = int(round(max(0, H - line_h - size * 0.9)))

    canvas = Image.new("L", (W * SUPERSAMPLE, line_h * SUPERSAMPLE), 0)
    x0, y0, x1, y1 = font.getbbox(opts.caption)
    x = (W * SUPERSAMPLE - font.getlength(opts.caption)) / 2
    y = (line_h * SUPERSAMPLE - (y1 - y0)) / 2 - y0  # vertically centred on the glyphs
    ImageDraw.Draw(canvas).text((x, y), opts.caption, font=font, fill=255)
    stamp = np.asarray(canvas.resize((W, line_h), Image.LANCZOS), dtype=np.float32) / 255.0
    band = ink[top:top + line_h]
    ink[top:top + line_h] = 1.0 - (1.0 - band) * (1.0 - stamp[: band.shape[0]])
    return ink
