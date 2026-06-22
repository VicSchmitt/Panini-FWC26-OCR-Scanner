# Panini World Cup 2026 Sticker Code Scanner

A webcam scanner for cataloguing **Panini FIFA World Cup 2026** sticker
cards in bulk. Point it at the little code in the top-right of each card
back (e.g. `ESP 8`, `TUN 13`), and it conveyor-belt scans them: hold a
card, it flashes green and logs the code, you swap in the next one — no
typing, no clicking.

Built for quickly cataloguing duplicates so you can list them for trades.

![status](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-blue)
![license](https://img.shields.io/badge/license-MIT-green)

## How it works

- Watches a fixed region of the webcam feed (you draw it once during calibration).
- Waits for the card to stop moving, then reads the code.
- The **3-letter country code** is read with Tesseract OCR, then snapped to
  the closed set of 49 valid codes (so a misread `O`/`Q` can't produce a
  fake country).
- The **number** (always 1-20) is read via optional template matching against
  reference images you capture once from your own webcam — this is far more
  reliable than OCR for digits that look alike (4 vs 6, 6 vs 8).
- Confirmed codes are appended live to `scanned_cards.csv` and
  `scanned_cards.txt`.

## Requirements

- Python 3.8+
- A webcam
- Tesseract OCR (installed separately — see below)
- Python packages in `requirements.txt`

## Installation

### 1. Install Tesseract (the OCR engine)

**macOS** (via [Homebrew](https://brew.sh)):
```bash
brew install tesseract
```

**Linux** (Debian/Ubuntu):
```bash
sudo apt-get install tesseract-ocr libtesseract-dev libleptonica-dev pkg-config
```

**Windows:** install the [UB-Mannheim Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki).
Note its install path (e.g. `C:\Program Files\Tesseract-OCR`).

### 2. Install the Python packages

```bash
pip install -r requirements.txt
```

> **About `tesserocr`:** this project uses `tesserocr` (an in-process C++
> binding) rather than `pytesseract`, because it keeps one OCR engine alive
> in memory instead of spawning a new process per scan — the difference is
> ~6 ms vs ~100-400 ms per read, which is the difference between an instant
> conveyor belt and a frustrating one.
>
> `tesserocr` is easy to install on macOS/Linux but can be tricky on
> **Windows** — the most reliable route there is conda:
> `conda install -c conda-forge tesserocr`. If `pip install tesserocr`
> fails on macOS/Linux, make sure Tesseract and `pkg-config` are installed
> first (see step 1), then retry with `pip install tesserocr --no-cache-dir`.

### tessdata location

On startup the script auto-detects your `tessdata` folder and prints which
one it found. If it reports it couldn't find one, set the `TESSDATA_PREFIX`
environment variable to the folder containing `eng.traineddata`, e.g.:

```bash
# macOS/Linux
export TESSDATA_PREFIX=/opt/homebrew/share/tessdata
# Windows (PowerShell)
$env:TESSDATA_PREFIX = "C:\Program Files\Tesseract-OCR\tessdata"
```

## Usage

Run everything from the folder containing `scan_cards.py` (it reads and
writes its config and output files there).

### 1. Calibrate (once)

Set up your card holder/jig, place a card with the code visible, then:

```bash
python scan_cards.py --calibrate
```

Drag a rectangle around just the code (snug, with a little margin — it
doesn't need to be pixel-perfect). Press `s` to save, `r` to redraw, `q`
to quit. You only need to redo this if the camera or jig moves.

### 2. Capture digit templates (optional but HIGHLY RECOMMENDED for accuracy)

Improves number accuracy by matching against reference images of each
number, captured from your own webcam:

```bash
python scan_cards.py --capture-digits
```

It walks through numbers 1-20. For each, show any card whose code ends in
that number (the country doesn't matter — the number font is identical on
all cards), let it settle, and confirm the preview that appears top-right.

YOU WILL LIKELY NEED TO SKIP #13 DUE TO THE DIFFERENT CONTRAST

- `SPACE` / `ENTER` — accept and advance
- `r` — retry
- `s` — skip this number (falls back to OCR for it)
- `q` — quit (progress saved as you go)

Templates are stored in a `digit_templates/` folder. Without them, the
script still works — it just uses OCR for numbers, with letter/digit
lookalike correction.

### 3. Scan

```bash
python scan_cards.py
```

The box around your calibrated region changes colour:

- **Orange — "MOVING..." / "SETTLING..."** — card still moving or settling.
- **Yellow — "SCANNING..."** — settled, reading.
- **Green — "GOT IT: XXX ##"** — locked and logged; swap in the next card.

Press `q` to quit. Output is saved incrementally, so quitting early loses
nothing.

### Options

| Flag | Description |
|------|-------------|
| `--calibrate` | Draw and save the crop box (run first) |
| `--capture-digits` | Capture number templates 1-20 from the webcam |
| `--camera N` | Use webcam index N (default 0; try 1, 2, … for multiple cameras) |
| `--debug` | Show OCR / history / template-match overlays while scanning |

## Output

`scanned_cards.csv` — one row per scan, with timestamps:

```
code,timestamp
ESP 8,2026-06-21 14:03:11
TUN 13,2026-06-21 14:03:14
```

`scanned_cards.txt` — a plain comma-separated list, formatted for pasting
into a trade post:

```
ESP8, TUN13, ESP8, ...
```

Both include duplicates on purpose — that's how you see which codes you
have multiples of. For per-code counts, open the CSV in a spreadsheet and
use a pivot table or `COUNTIF`.

## Tips

- **Lighting is the single biggest factor.** Even, glare-free light on the
  card back beats every software tweak.
- Hold each card still for ~1 second before swapping.
- The crop box doesn't need to be exact — the script auto-tightens to the
  text internally.

## Tuning

Constants at the top of `scan_cards.py` (the "Tunables" section) control
behaviour, e.g. `STILL_SECONDS` (settle time before reading) and
`TEMPLATE_MIN_SCORE` / `TEMPLATE_MIN_MARGIN` (how confident a template
match must be). Run with `--debug` to see live OCR and match diagnostics.

## Adapting for other sticker sets

This is tuned for the Panini World Cup 2026 set. To adapt it:

- Replace `VALID_COUNTRY_CODES` with the codes used in your set.
- Review `VISUAL_LETTER_LOOKALIKES` for any new same-looking-letter
  collisions your codes introduce.
- Adjust `MAX_STICKER_NUM` if numbers go beyond 20.
- Re-run `--calibrate` and `--capture-digits` for your cards.

## License

MIT — see [LICENSE](LICENSE).
