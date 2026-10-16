"""Subject cut-out (rembg) so text follows hair/face edges, not just an ellipse."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

MODEL = os.environ.get("LYRICART_REMBG_MODEL", "u2net_human_seg")
_SESSION = None


def subject_mask(img: Image.Image) -> np.ndarray:
    """0..1 float mask (same size as img): 1 = person/subject, 0 = background."""
    global _SESSION
    from rembg import new_session, remove  # heavy import, only when needed

    if _SESSION is None:
        _SESSION = new_session(MODEL)
    scale = 1024 / max(img.size)
    small = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS) if scale < 1 else img
    mask = remove(small.convert("RGB"), session=_SESSION, only_mask=True)
    if mask.size != img.size:
        mask = mask.resize(img.size, Image.BILINEAR)
    return np.asarray(mask, dtype=np.float32) / 255.0
