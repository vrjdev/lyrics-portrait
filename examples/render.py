"""Re-render the example gallery: python examples/render.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from fastapi.testclient import TestClient  # noqa: E402

from server import app  # noqa: E402

EXAMPLES = [("sample1", "auld-lang-syne"), ("sample2", "auld-lang-syne"), ("sample3", "auld-lang-syne")]

client = TestClient(app)
(ROOT / "sampleOutput").mkdir(exist_ok=True)
for photo, song in EXAMPLES:
    r = client.post("/api/lyric-art",
                    files={"image": ("p.jpg", (ROOT / "photos" / f"{photo}.jpg").read_bytes(), "image/jpeg")},
                    data={"lyrics": (ROOT / "lyrics" / f"{song}.txt").read_text(),
                          "output": "4k-landscape", "quality": "full"})
    r.raise_for_status()
    (ROOT / "sampleOutput" / f"{photo}.png").write_bytes(r.content)
    print(f"{photo}: {r.headers['x-face-kind']}")
