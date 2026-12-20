# Lyrics Portrait

Upload a photo + song lyrics → a portrait drawn entirely with the lyrics: head & hair down to the
collar, centred on the canvas, layered lyrics in the shadows, whole lines trailing off the edges.

Slight editing through the UI will be required, to make the final output beautiful.

```bash
pip install -r requirements.txt
uvicorn server:app --reload        # UI at http://127.0.0.1:8000/, API docs at /docs
```

First run downloads two models: YuNet face detection (`models/`, 230 KB) and rembg's
`u2net_human_seg` (`~/.rembg`, 176 MB).

## Examples

| Original | Lyric portrait |
|---|---|
| <img src="examples/photos/sample1.jpg" width="380" alt="Side profile photo of a bearded man"> | <img src="examples/sampleOutput/sample1.png" width="380" alt="The same profile drawn with the lyrics of Auld Lang Syne"> |

[`sample1.jpg`](examples/photos/sample1.jpg) drawn with the lyrics of *Auld Lang Syne*.
Photo from [Magnific](https://www.magnific.com/free-photos-vectors/portrait-side-view) (free licence).

More samples, with their source photos and outputs, are in [`examples/`](examples/):
[photos](examples/photos/), [outputs](examples/sampleOutput/), and the credits in
[examples/README.md](examples/README.md).

## How it works

1. **Region** – YuNet finds the face (Haar cascades as fallback, incl. profiles). The lyrics cover
   the person's silhouette (rembg) from the top of the hair down to the **collar**: where the
   neck's skin gives way to the shirt (or, failing that, where the silhouette widens into the
   shoulders), with a ragged edge that never dips below it. `extend` reaches further down;
   `extend_top` stacks whole lyric lines above the head.
2. **Compose** – that region is centred on the output canvas at `fill` of its height.
3. **Tone** – brightness / contrast / gamma, plus a facial-detail boost (CLAHE + unsharp).
4. **Layers** – `layers` overlapping layers of continuous lyric lines (one font, one size,
   `lines` rows across the head). Each layer is clipped per pixel to where the photo is darker
   than its threshold: midtones get one layer, shadows get them all (near-solid black), and
   letters are cut along the face's tone edges, which keeps features crisp.
5. **Trailing phrases** – whole lyric lines (one per lyric line) run out of the silhouette and
   sit above the head; on the side the face looks toward they start at the profile edge.
6. **Finish** – paper colour with a spotlight, faint photo ghost, ink bleed.

## API — `POST /api/lyric-art` (multipart) → PNG

| field | default | meaning |
|---|---|---|
| `image`, `lyrics` / `lyrics_file` | required | photo; lyrics, one phrase per line |
| `uppercase` | false | set the lyrics in capitals |
| `output` | `4k-landscape` | id from `GET /api/outputs`: screen sizes, or canvas sizes (`canvas-24x36`, `canvas-36x24`, `canvas-20x20`, …) |
| `quality` | `preview` | `preview` renders at `preview_side` (1600) for speed; `full` = exact output pixels; for canvas sizes, the print-ready file |
| `wrap`, `depth` | `gallery`, 0.75 | canvas print file: `gallery` (art continues around the sides), `mirror`, `white`, `black` edges; stretcher depth 0.75 or 1.5 in. The file is the front face + (depth + ¼ in) on every side at 150 DPI (less on the largest sizes, max 6000 px); `X-Canvas` describes it |
| `fill` | 0.72 | face size |
| `focus` | `head` | `head` (to the collar), `shoulders`, `face`, `full` |
| `extend` | 0 | below the collar: 0 = where the shirt starts, 1 = shoulders |
| `extend_top` | 0 | above the head: 0 = nothing, 1 = a tall stack of lyric lines (the portrait shrinks a little to make room) |
| `remove_bg` | true | keep only the person |
| `contrast`, `brightness`, `gamma`, `detail` | 1.2, 0, 1, 0.6 | face tone |
| `font`, `lines` | `lucida`, 46 | font id from `GET /api/fonts`; text lines across the head |
| `layers`, `trailing`, `ghost`, `bleed`, `spotlight` | 5, 0.45, 0.18, 0.5, 1 | shadow density, trailing phrases, photo ghost, ink bleed, background spotlight |
| `background`, `ink` | `#ebebeb`, `#111111` | paper (or `transparent`) and text colour |
| `seed` | 7 | layout variation (the UI's "Shuffle text layout") |
| `caption`, `caption_font`, `caption_size`, `caption_bold` | none, `lucida`, 1, false | optional line of text at the bottom, under the portrait (a title, names, a date); its own font, size (0.5–2.5) and weight; long text shrinks to fit |
| `face_box` | auto | `x,y,w,h` fractions; overrides detection (`X-Face-Box` header reports the detected box) |

Errors: `422` no face found (pass `face_box` or `focus=full`), `400` bad input / unknown font or
size, `413` > 20 MB.

Canvas sizes: 8×10 to 40×60 in (portrait and landscape) and 12×12 to 36×36 in (square).

The UI adds background presets, similar shades and paper tints taken from your photo, and a
canvas-print mockup drawn in the browser: unframed (showing the wrapped edge) or in a black,
white, walnut, birch or gold floater frame; 0.75 or 1.5 in deep; matte or satin; shown on a
plain wall or above a queen bed in a bedroom, to real-world scale. Downloadable as PNG.

`pytest tests` runs the smoke tests.

## License

Licensed under the [Apache License 2.0](LICENSE): you may use, modify and distribute
this project, including commercially.

If you redistribute it, original or modified, you must keep the `LICENSE` and
[`NOTICE`](NOTICE) files, which credit the author and this repository, and mark the
files you changed.

### How to credit

If you use Lyrics Portrait, in code, in an app or website built on it, or for artwork
you publish, please credit it like this:

> Made with Lyrics Portrait by Rajesh Vakkalagadda: https://github.com/vrjdev/lyrics-portrait

Third-party components (the bundled YuNet face model) are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
