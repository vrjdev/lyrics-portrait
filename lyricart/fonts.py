"""Font families offered in the UI (the regular face sets the lyrics; bold is kept for callers that want it).

Each family lists candidate files (path, face index inside a .ttc); the first
that exists wins. Families with no installed file are hidden from the UI.
"""

from __future__ import annotations

import os
from functools import lru_cache

from PIL import ImageFont

MAC = "/System/Library/Fonts"
SUP = "/System/Library/Fonts/Supplemental"
DEJAVU = "/usr/share/fonts/truetype/dejavu"
LIB = "/usr/share/fonts/truetype/liberation"

Spec = tuple[str, int]  # (path, index in collection)

# id: (label, style group, regular candidates, bold candidates)
FAMILIES: dict[str, tuple[str, str, list[Spec], list[Spec]]] = {
    "avenir": ("Avenir Next", "Sans", [(f"{MAC}/Avenir Next.ttc", 5)], [(f"{MAC}/Avenir Next.ttc", 2)]),
    "lucida": ("Lucida Grande", "Sans", [(f"{MAC}/LucidaGrande.ttc", 0)], [(f"{MAC}/LucidaGrande.ttc", 1)]),
    "helvetica": ("Helvetica Neue", "Sans", [(f"{MAC}/HelveticaNeue.ttc", 0)], [(f"{MAC}/HelveticaNeue.ttc", 1)]),
    "gill": ("Gill Sans", "Sans", [(f"{SUP}/GillSans.ttc", 0)], [(f"{SUP}/GillSans.ttc", 1)]),
    "futura": ("Futura", "Sans", [(f"{SUP}/Futura.ttc", 0)], [(f"{SUP}/Futura.ttc", 2)]),
    "rounded": ("Arial Rounded", "Sans", [(f"{SUP}/Arial.ttf", 0)], [(f"{SUP}/Arial Rounded Bold.ttf", 0)]),
    "optima": ("Optima", "Sans", [(f"{MAC}/Optima.ttc", 0)], [(f"{MAC}/Optima.ttc", 1)]),
    "georgia": ("Georgia", "Serif", [(f"{SUP}/Georgia.ttf", 0)], [(f"{SUP}/Georgia Bold.ttf", 0)]),
    "baskerville": ("Baskerville", "Serif", [(f"{SUP}/Baskerville.ttc", 0)], [(f"{SUP}/Baskerville.ttc", 1)]),
    "palatino": ("Palatino", "Serif", [(f"{MAC}/Palatino.ttc", 0)], [(f"{MAC}/Palatino.ttc", 2)]),
    "typewriter": ("American Typewriter", "Typewriter", [(f"{SUP}/AmericanTypewriter.ttc", 0)],
                   [(f"{SUP}/AmericanTypewriter.ttc", 2)]),
    "courier": ("Courier New", "Typewriter", [(f"{SUP}/Courier New.ttf", 0)], [(f"{SUP}/Courier New Bold.ttf", 0)]),
    "marker": ("Marker Felt", "Hand", [(f"{MAC}/MarkerFelt.ttc", 0)], [(f"{MAC}/MarkerFelt.ttc", 1)]),
    "noteworthy": ("Noteworthy", "Hand", [(f"{MAC}/Noteworthy.ttc", 0)], [(f"{MAC}/Noteworthy.ttc", 1)]),
    "impact": ("Impact", "Poster", [(f"{SUP}/Impact.ttf", 0)], [(f"{SUP}/Impact.ttf", 0)]),
    # Portable fallbacks (Linux / anywhere these are installed)
    "dejavu": ("DejaVu Sans", "Sans", [(f"{DEJAVU}/DejaVuSans.ttf", 0)], [(f"{DEJAVU}/DejaVuSans-Bold.ttf", 0)]),
    "liberation": ("Liberation Sans", "Sans", [(f"{LIB}/LiberationSans-Regular.ttf", 0)],
                   [(f"{LIB}/LiberationSans-Bold.ttf", 0)]),
}
DEFAULT = "lucida"  # close to the hand-made lyric portraits' type


def _first(candidates: list[Spec]) -> Spec | None:
    for path, index in candidates:
        if os.path.exists(path):
            return path, index
    return None


def _matplotlib_dejavu() -> Spec | None:
    try:  # matplotlib bundles DejaVu Sans; a last resort anywhere
        import matplotlib

        path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans.ttf")
        return (path, 0) if os.path.exists(path) else None
    except Exception:  # missing, or broken by a numpy ABI mismatch
        return None


@lru_cache(maxsize=None)
def available() -> list[dict]:
    """Families with an installed regular face, for the UI dropdown."""
    out = []
    for fid, (label, group, regular, _bold) in FAMILIES.items():
        if _first(regular):
            out.append({"id": fid, "label": label, "group": group})
    return out


@lru_cache(maxsize=None)
def resolve(family: str) -> tuple[Spec | None, Spec | None]:
    """(regular, bold) specs for a family; unknown/missing families fall back gracefully."""
    order = [family, DEFAULT] + [f["id"] for f in available()]
    for fid in order:
        if fid in FAMILIES:
            regular = _first(FAMILIES[fid][2])
            if regular:
                return regular, _first(FAMILIES[fid][3]) or regular
    fallback = _matplotlib_dejavu()
    return fallback, fallback


@lru_cache(maxsize=256)
def load(spec: Spec | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if spec is None:
        return ImageFont.load_default(size)
    return ImageFont.truetype(spec[0], size, index=spec[1])

