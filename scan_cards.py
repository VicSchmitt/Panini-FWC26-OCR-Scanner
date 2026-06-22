#!/usr/bin/env python3
"""
Panini World Cup 2026 card-back code scanner.

Two modes:
  python scan_cards.py --calibrate    -> draw the crop box once, save it
  python scan_cards.py                -> conveyor-belt scanning mode

Hold a card under the webcam (in your jig) so the code (e.g. "ESP 8",
"TUN 13") sits inside the saved crop box. The window shows:
  - Yellow "SCANNING..." while it hasn't locked a confident read
  - Green flash + beep + log entry the moment it confirms a code
  - It then waits for the box to change (i.e. you swapping the card)
    before it will arm again, so you don't get duplicate reads while
    your hand is still in frame.

Output: scanned_cards.csv (code, timestamp), in the same folder.
"""

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
from PIL import Image
from tesserocr import PyTessBaseAPI, PSM, OEM

CONFIG_PATH = "crop_config.json"
CSV_PATH = "scanned_cards.csv"
TXT_PATH = "scanned_cards.txt"

# Set from command-line flags in main(); see --camera and --debug.
CAMERA_INDEX = 0       # which webcam to use (0 is the default/built-in)
DEBUG = False          # when True, scan mode shows raw OCR / history / match overlays

# --- Tunables -----------------------------------------------------------
CONFIRM_FRAMES = 4          # how many matching reads (out of HISTORY_LEN) needed to confirm a code
HISTORY_LEN = 10            # rolling window of recent OCR reads
EMPTY_FRAMES_TO_REARM = 4   # consecutive "no good read" frames needed before re-arming
FLASH_SECONDS = 1.0         # how long the green flash / locked state stays on screen
STILL_SECONDS = 1.0         # how long the crop must be motion-free before OCR results start counting
MOTION_THRESHOLD = 8.0      # mean pixel difference (0-255 scale) above which the crop counts as "moving"
TEMPLATE_MIN_SCORE = 0.80   # min pixel-agreement for a template match to be trusted
TEMPLATE_MIN_MARGIN = 0.02  # min lead of best match over 2nd-best to be trusted

# Code pattern: 3 letters, optional space, 1-2 digits  (e.g. ESP8, ESP 8, TUN13)
CODE_RE = re.compile(r"^([A-Z]{3})\s?(\d{1,2})$")

# Sticker numbers for any one country only go up to ~20, so we can hard-bias
# OCR toward digits in that trailing position.
MAX_STICKER_NUM = 20

# Common OCR mix-ups where a digit gets misread as a similar-looking letter.
# Keyed by the wrongly-read letter -> the digit it's almost certainly meant
# to be, used ONLY on the trailing "number" portion of a code (never on the
# leading 3-letter country code).
LETTER_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1",
    "Z": "2",
    "E": "3",
    "A": "4", "G": "4", "H": "4",
    "S": "5",
    "B": "8",
}

# The complete closed set of valid 3-letter country codes for this set.
# Any OCR read for the country-code portion MUST resolve to one of these -
# nothing else is a real code, so this is the strongest constraint we have.
# NOTE: this list is specific to the Panini FIFA World Cup 2026 sticker set.
# If you adapt this script for a different set, replace these with that set's
# codes (and review VISUAL_LETTER_LOOKALIKES below for any new collisions).
VALID_COUNTRY_CODES = {
    "ALG", "ARG", "AUS", "AUT", "BEL", "BIH", "BRA", "CAN", "CPV", "COL",
    "CRO", "CUW", "CZE", "COD", "ECU", "EGY", "ENG", "FRA", "GER", "GHA",
    "HAI", "IRN", "IRQ", "CIV", "JPN", "JOR", "MEX", "MAR", "NED", "NZL",
    "NOR", "PAN", "PAR", "POR", "QAT", "KSA", "SCO", "SEN", "RSA", "KOR",
    "ESP", "SWE", "SUI", "TUN", "TUR", "USA", "URU", "UZB", "FWC",
}

# Pairs of letters that commonly get confused with each other by OCR because
# they look visually similar in a bold sans-serif font (NOT phonetic or
# spelling similarity - e.g. J and N are spelled similarly to "JOR"/"NOR"
# but don't look alike, so they're deliberately excluded). Used to correct
# the 3-letter country-code portion only, one character at a time.
VISUAL_LETTER_LOOKALIKES = {
    "O": {"Q", "D", "C", "G"},
    "Q": {"O"},
    "D": {"O"},
    "C": {"O", "G"},
    "G": {"O", "C"},
    "I": {"L"},
    "L": {"I"},
    "S": {"5"},
    "B": {"8"},
    "U": {"V"},
    "V": {"U", "Y"},  # the Y glyph on these cards has straight arms and OCRs as V
    "Y": {"V"},
}


def crop_motion_score(prev_gray, curr_gray):
    """
    Mean absolute pixel difference between two same-sized grayscale crops.
    Low score = essentially still; high score = something moved (a card
    sliding in/out, a hand passing through, etc). Returns a large number
    if shapes don't match (treated as "definitely moving").
    """
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 999.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    return float(np.mean(diff))


def find_tessdata_path():
    """
    tesserocr needs to be told where tessdata (the trained language files)
    lives, and this varies by OS and install method. Order of preference:

    1. The TESSDATA_PREFIX environment variable, if set (works on any OS -
       set it yourself if auto-detection fails).
    2. A list of common install locations across macOS, Linux, and Windows.
    3. None, letting tesserocr fall back to its own default search.
    """
    import glob

    # 1. Explicit override via environment variable
    env_path = os.environ.get("TESSDATA_PREFIX")
    if env_path and os.path.exists(os.path.join(env_path, "eng.traineddata")):
        return env_path

    # 2. Common per-OS locations
    candidates = [
        # macOS (Homebrew)
        "/opt/homebrew/share/tessdata/",            # Apple Silicon
        "/usr/local/share/tessdata/",                # Intel Mac
        "/opt/homebrew/Cellar/tesseract/*/share/tessdata/",
        "/usr/local/Cellar/tesseract/*/share/tessdata/",
        # Linux (Debian/Ubuntu/Fedora/Arch)
        "/usr/share/tesseract-ocr/5/tessdata/",
        "/usr/share/tesseract-ocr/4.00/tessdata/",
        "/usr/share/tesseract/tessdata/",
        "/usr/share/tessdata/",
        # Windows (default installer locations)
        r"C:\Program Files\Tesseract-OCR\tessdata",
        r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
    ]
    for c in candidates:
        if "*" in c:
            matches = glob.glob(c)
            if matches:
                return matches[0]
        elif os.path.isdir(c) and os.path.exists(os.path.join(c, "eng.traineddata")):
            return c
    return None  # let tesserocr try its own default search


def load_crop():
    if not os.path.exists(CONFIG_PATH):
        print(f"No {CONFIG_PATH} found. Run with --calibrate first.")
        sys.exit(1)
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    return cfg["x"], cfg["y"], cfg["w"], cfg["h"]


def save_crop(x, y, w, h):
    with open(CONFIG_PATH, "w") as f:
        json.dump({"x": x, "y": y, "w": w, "h": h}, f)
    print(f"Saved crop region to {CONFIG_PATH}: x={x} y={y} w={w} h={h}")


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Could not open webcam (index {CAMERA_INDEX}). "
              f"If you have multiple cameras, try a different index with "
              f"--camera 1 (or 2, etc.).")
        sys.exit(1)
    return cap


def preprocess_for_ocr(crop_bgr):
    """Upscale + threshold the crop, then auto-tighten to just the text."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # Upscale - small text benefits a lot from this
    scale = 4
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Light denoise, then a single GLOBAL threshold (Otsu's method picks the
    # cutoff automatically from the image histogram). We deliberately do NOT
    # use adaptive thresholding here: with bold, thick-stroke letters on a
    # solid-color pill/box background, adaptive thresholding's local-mean
    # comparison ends up close to the stroke's own brightness and only the
    # *edges* of each letter cross the threshold - it hollows the letters
    # into outlines, which Tesseract (trained on solid-stroke text) usually
    # can't read at all. A single global threshold keeps the letter fills
    # solid, which is what matters here since the jig has consistent, even
    # lighting on a single flat color background per design.
    gray = cv2.bilateralFilter(gray, 5, 50, 50)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    thresh = _autocrop_to_text(thresh)

    # The codes can be light-on-dark (pill/box) OR dark-on-light depending on
    # card design, so also try the inverted version and let the caller pick
    # whichever OCRs cleanly.
    inv = cv2.bitwise_not(thresh)
    return thresh, inv


def _autocrop_to_text(thresh_img):
    """
    If the calibration box was drawn a bit generously (including some of a
    rounded pill border, FIFA logo background, etc.), this tightens the
    image to just the letter-shaped blobs before handing it to Tesseract.

    Why this matters: a card design like "SCO 3" sitting inside a big dark
    rounded pill produces one giant connected blob once thresholded, with
    the letters as holes inside it. That giant blob confuses Tesseract's
    text-line segmenter even though the letters themselves are perfectly
    readable. We find all contours (including holes, via RETR_CCOMP),
    keep only the ones that are letter-sized (a small fraction of the
    total crop area - filters out both the full-frame border contour and
    any giant pill/background blob), and crop to their union with a
    small margin.
    """
    h, w = thresh_img.shape
    total_area = w * h
    contours, _ = cv2.findContours(thresh_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    letter_boxes = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area_frac = (cw * ch) / total_area
        # Letters are small relative to the whole crop; this range comfortably
        # covers a handful of characters while excluding full-crop borders
        # and large solid background shapes (pills, logo blobs, etc.)
        if 0.001 < area_frac < 0.12:
            letter_boxes.append((x, y, x + cw, y + ch))

    if not letter_boxes:
        # Nothing letter-sized found (e.g. a near-empty or fully blank crop)
        # - fall back to the original image rather than erroring out.
        return thresh_img

    x0 = min(b[0] for b in letter_boxes)
    y0 = min(b[1] for b in letter_boxes)
    x1 = max(b[2] for b in letter_boxes)
    y1 = max(b[3] for b in letter_boxes)

    pad = 15
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)

    return thresh_img[y0:y1, x0:x1]


def array_to_pil(gray_img):
    """tesserocr wants a PIL Image, not a raw numpy array."""
    return Image.fromarray(gray_img)


# --- Digit template matching ------------------------------------------------
# The number portion (1-20) is the part Tesseract struggles with most (4 vs 6,
# 6 vs 8, etc.). Since there are only 20 possible numbers, we can match the
# number region against reference bitmaps captured from the same webcam through
# the same preprocessing, which is far more robust than abstract digit OCR.

TEMPLATE_DIR = "digit_templates"
TEMPLATE_CANVAS = (64, 96)   # (height, width) canonical size for matching


def segment_characters(thresh_img):
    """
    Given the thresholded, autocropped text image (white characters on black),
    return character bounding boxes sorted left-to-right. Each letter/digit is
    one external contour (interior holes of 6/8/0 etc. don't split it).
    """
    h, w = thresh_img.shape
    contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        # A real character is a decent fraction of the text height and not the
        # full width of the crop (which would be a stray border/blob).
        if ch > 0.4 * h and cw < 0.5 * w and cw > 0.01 * w:
            boxes.append((x, y, cw, ch))
    boxes.sort(key=lambda b: b[0])
    return boxes


def isolate_number_region(thresh_img):
    """
    From the thresholded text image, drop the first 3 characters (the country
    code letters) and return a tight binary crop of just the trailing number
    (1-2 digits). Returns None if segmentation didn't find at least 4 chars.
    """
    boxes = segment_characters(thresh_img)
    if len(boxes) < 4:
        return None
    num_boxes = boxes[3:]
    x0 = min(b[0] for b in num_boxes)
    y0 = min(b[1] for b in num_boxes)
    x1 = max(b[0] + b[2] for b in num_boxes)
    y1 = max(b[1] + b[3] for b in num_boxes)
    pad = 3
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(thresh_img.shape[1], x1 + pad), min(thresh_img.shape[0], y1 + pad)
    return thresh_img[y0:y1, x0:x1]


def normalize_for_template(num_img):
    """
    Resize a number crop to the canonical canvas, preserving aspect ratio and
    centering, so query and template bitmaps are directly comparable regardless
    of the absolute size they were captured at.
    """
    H, W = TEMPLATE_CANVAS
    h, w = num_img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((H, W), dtype=np.uint8)
    scale = min(H / h, W / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(num_img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W), dtype=np.uint8)
    y_off = (H - nh) // 2
    x_off = (W - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    # Binarize to clean 0/255 after interpolation
    _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
    return canvas


def template_similarity(a, b):
    """
    Fraction of pixels that agree between two same-size binary canvases, taking
    the best score over a few small shifts to tolerate slight misalignment.
    1.0 = identical, ~0.5 = unrelated.
    """
    best = 0.0
    total = a.size
    for dy in (-2, 0, 2):
        for dx in (-3, 0, 3):
            shifted = np.roll(np.roll(b, dy, axis=0), dx, axis=1)
            agree = np.count_nonzero(a == shifted)
            best = max(best, agree / total)
    return best


def load_templates():
    """Load saved digit templates as {number: canonical_binary_image}."""
    templates = {}
    if not os.path.isdir(TEMPLATE_DIR):
        return templates
    for n in range(1, 21):
        path = os.path.join(TEMPLATE_DIR, f"{n}.png")
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
                templates[n] = img
    return templates


def save_template(number, canonical_img):
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(TEMPLATE_DIR, f"{number}.png"), canonical_img)


def match_number(thresh_img, templates):
    """
    Isolate the number region from a thresholded crop and match it against the
    templates. Returns (best_number, best_score, second_score) or None if the
    number region couldn't be isolated. Caller decides whether the score /
    margin is good enough to trust.
    """
    num_img = isolate_number_region(thresh_img)
    if num_img is None:
        return None
    query = normalize_for_template(num_img)
    scores = []
    for n, tmpl in templates.items():
        scores.append((template_similarity(query, tmpl), n))
    if not scores:
        return None
    scores.sort(reverse=True)
    best_score, best_n = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0.0
    return best_n, best_score, second_score


def _match_country_code(letters_part):
    """
    Resolve an OCR'd 3-letter chunk to one of the valid country codes.

    - Exact match in VALID_COUNTRY_CODES -> accepted immediately.
    - Otherwise, look for codes that differ by exactly one character AND
      where that specific character is a known visual lookalike of what
      was read (e.g. read 'O' where a real code has 'Q'). If exactly one
      such code exists, accept it. If zero or more-than-one match, reject
      - we'd rather miss a read than confidently lock the wrong country.
    """
    if letters_part in VALID_COUNTRY_CODES:
        return letters_part

    if len(letters_part) != 3:
        return None

    candidates = []
    for code in VALID_COUNTRY_CODES:
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(letters_part, code)) if a != b]
        if len(diffs) != 1:
            continue
        _, read_char, real_char = diffs[0]
        if real_char in VISUAL_LETTER_LOOKALIKES.get(read_char, set()):
            candidates.append(code)

    if len(candidates) == 1:
        return candidates[0]
    return None  # no match, or genuinely ambiguous between multiple codes


def _fix_trailing_digits(cleaned):
    """
    Given an already-uppercased, punctuation-stripped string like 'ESP8',
    'ESPG', or 'TUNI3', assume the first 3 characters are the country code
    letters and everything after is meant to be the sticker number (1-20).
    Any letter in that trailing portion gets remapped via LETTER_TO_DIGIT
    if possible, and the leading letters are resolved against the known
    list of valid country codes. Returns (letters, digits) or None.
    """
    if len(cleaned) < 4 or len(cleaned) > 5:
        return None

    letters_part = cleaned[:3]
    if not letters_part.isalpha():
        return None

    matched_letters = _match_country_code(letters_part)
    if not matched_letters:
        return None

    digits_part = cleaned[3:]  # 1 or 2 characters, expected to be the number

    fixed_chars = []
    for ch in digits_part:
        if ch.isdigit():
            fixed_chars.append(ch)
        elif ch in LETTER_TO_DIGIT:
            fixed_chars.append(LETTER_TO_DIGIT[ch])
        else:
            return None  # genuinely unrecognizable character, give up
    fixed_digits = "".join(fixed_chars)

    if not fixed_digits or not (1 <= int(fixed_digits) <= MAX_STICKER_NUM):
        return None

    return matched_letters, fixed_digits


def normalize_candidate(text):
    """Try to coerce OCR output into CODE format 'ABC ##' or return None."""
    text = text.strip().upper()
    text = " ".join(text.split())  # collapse whitespace

    # Fast path: it already matches cleanly (e.g. 'ESP 8', 'TUN13').
    m = CODE_RE.match(text)
    if m:
        letters, digits = m.groups()
        matched_letters = _match_country_code(letters)
        if matched_letters and 1 <= int(digits) <= MAX_STICKER_NUM:
            return f"{matched_letters} {digits}"

    # Strip anything that isn't a letter/digit, then force-correct the
    # trailing 1-2 characters into digits (the sticker number is always
    # 1-20, so a letter there - e.g. 'G' misread for '4' - is almost
    # certainly an OCR error, not a real character) and resolve the
    # leading 3 letters against the closed set of valid country codes.
    cleaned = re.sub(r"[^A-Z0-9]", "", text)
    fixed = _fix_trailing_digits(cleaned)
    if fixed:
        letters, digits = fixed
        return f"{letters} {digits}"

    return None


def append_to_csv(code):
    file_exists = os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["code", "timestamp"])
        writer.writerow([code, time.strftime("%Y-%m-%d %H:%M:%S")])


def rewrite_txt(all_codes):
    """Write scanned_cards.txt as a single comma-separated line, e.g. ESP6, FRA9, ..."""
    # Codes are stored as "ESP 8" internally; collapse to "ESP8" style with no space
    # to match the requested format (ESP6, FRA9, etc.) - comma+space separated.
    compact = [c.replace(" ", "") for c in all_codes]
    with open(TXT_PATH, "w") as f:
        f.write(", ".join(compact))


def beep():
    # Terminal bell - works without extra dependencies on any OS. Audible
    # only if the terminal has its bell enabled; falls back silently if not.
    sys.stdout.write("\a")
    sys.stdout.flush()


def load_existing_codes():
    codes = []
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH) as f:
            reader = csv.DictReader(f)
            codes = [row["code"] for row in reader]
    return codes


# --- Calibration mode -----------------------------------------------------

def run_calibration():
    print("Calibration mode.")
    print("Place a card in your jig so the code is visible, then drag a")
    print("rectangle over the code on the live preview window.")
    print("Press 's' to save the box, 'r' to reset/redraw, 'q' to quit.\n")

    cap = open_camera()
    window = "Calibrate - drag a box over the code, then press 's'"
    cv2.namedWindow(window)

    box = {"start": None, "end": None, "drawing": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            box["start"] = (x, y)
            box["end"] = (x, y)
            box["drawing"] = True
        elif event == cv2.EVENT_MOUSEMOVE and box["drawing"]:
            box["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            box["end"] = (x, y)
            box["drawing"] = False

    cv2.setMouseCallback(window, on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read from webcam.")
            break

        display = frame.copy()
        if box["start"] and box["end"]:
            cv2.rectangle(display, box["start"], box["end"], (0, 255, 0), 2)

        cv2.putText(
            display, "Drag box over code | 's'=save 'r'=reset 'q'=quit",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Quit without saving.")
            break
        elif key == ord("r"):
            box["start"], box["end"] = None, None
        elif key == ord("s"):
            if box["start"] and box["end"]:
                x1, y1 = box["start"]
                x2, y2 = box["end"]
                x, y = min(x1, x2), min(y1, y2)
                w, h = abs(x2 - x1), abs(y2 - y1)
                if w > 5 and h > 5:
                    save_crop(x, y, w, h)
                    break
                else:
                    print("Box too small, try again.")
            else:
                print("Draw a box first.")

    cap.release()
    cv2.destroyAllWindows()


# --- Digit template capture mode --------------------------------------------

def run_capture_digits():
    """
    Walk through numbers 1-20, capturing a clean template bitmap of each from
    the live webcam (same camera + same preprocessing as scan mode). For each
    number, show any card whose code ends in that number; hold steady; the
    isolated number region is previewed; press SPACE/ENTER to accept, 'r' to
    retry, 's' to skip, 'q' to quit.
    """
    x, y, w, h = load_crop()
    cap = open_camera()
    window = "Capture digit templates (SPACE=accept  r=retry  s=skip  q=quit)"
    cv2.namedWindow(window)

    existing = load_templates()
    if existing:
        print(f"Found {len(existing)} existing templates; you can re-capture or skip them.")

    prev_gray_small = None
    still_since = None

    number = 1
    captured = dict(existing)

    print("Digit capture mode. For each number 1-20, show a card whose code "
          "ends in that number, hold steady, and press SPACE to accept.\n")

    while number <= 20:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read from webcam.")
            break

        h_frame, w_frame = frame.shape[:2]
        x2, y2 = min(x + w, w_frame), min(y + h, h_frame)
        crop = frame[y:y2, x:x2]
        now = time.time()

        # Motion gate (same idea as scan mode)
        moving = True
        if crop.size > 0:
            small = cv2.resize(crop, (60, 24), interpolation=cv2.INTER_AREA)
            gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            motion = crop_motion_score(prev_gray_small, gray_small)
            prev_gray_small = gray_small
            moving = motion > MOTION_THRESHOLD
        if moving:
            still_since = None
        elif still_since is None:
            still_since = now
        is_still = still_since is not None and (now - still_since) >= STILL_SECONDS

        # Try to isolate the number region for live preview
        preview = None
        if crop.size > 0:
            thresh, _ = preprocess_for_ocr(crop)
            num_img = isolate_number_region(thresh)
            if num_img is not None:
                preview = normalize_for_template(num_img)

        display = frame.copy()
        already = " (already captured)" if number in captured else ""
        status = "READY - press SPACE" if (is_still and preview is not None) else (
            "hold still..." if not moving else "MOVING...")
        color = (0, 255, 0) if (is_still and preview is not None) else (0, 165, 255)
        cv2.rectangle(display, (x, y), (x2, y2), color, 3)
        cv2.putText(display, f"Show number: {number}{already}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(display, status, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, "SPACE=accept  r=retry  s=skip  q=quit", (10, h_frame - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Show the isolated number preview in the corner so the user can confirm
        # it grabbed the right thing before accepting.
        if preview is not None:
            ph, pw = preview.shape
            preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
            display[10:10 + ph, w_frame - pw - 10:w_frame - 10] = preview_bgr
            cv2.rectangle(display, (w_frame - pw - 10, 10),
                          (w_frame - 10, 10 + ph), (0, 255, 0), 1)

        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Quit capture.")
            break
        elif key == ord("s"):
            print(f"Skipped number {number}.")
            number += 1
        elif key == ord("r"):
            still_since = None  # force a fresh settle
        elif key in (ord(" "), 13):  # SPACE or ENTER
            if is_still and preview is not None:
                save_template(number, preview)
                captured[number] = preview
                print(f"Captured template for {number}.")
                number += 1
                still_since = None
            else:
                print("Not settled yet or no number detected - hold steady.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nCapture done. {len(captured)}/20 templates saved in '{TEMPLATE_DIR}/'.")
    missing = [n for n in range(1, 21) if n not in captured]
    if missing:
        print(f"Still missing templates for: {missing} "
              f"(scan mode will fall back to OCR for those numbers).")


class OcrWorker:
    """
    Runs OCR in a background thread using a single persistent tesserocr
    API instance (in-process, no subprocess spawn per call), so the camera
    preview never freezes and OCR calls are fast (single-digit ms instead
    of 100s of ms from process-spawn overhead).
    """

    def __init__(self):
        self.lock = threading.Lock()
        self._crop = None
        self._crop_version = 0
        self._last_processed_version = -1
        self.latest_candidate = None
        self.latest_raw = ""
        self.last_ocr_ms = 0.0
        self._stop = False

        tessdata_path = find_tessdata_path()
        if tessdata_path:
            print(f"Using tessdata at: {tessdata_path}")
        else:
            print("Could not find tessdata directory automatically - "
                  "tesserocr will try its own default search path.")

        api_kwargs = dict(psm=PSM.SINGLE_LINE, oem=OEM.LSTM_ONLY)
        if tessdata_path:
            api_kwargs["path"] = tessdata_path
        self.api = PyTessBaseAPI(**api_kwargs)
        self.api.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")

        # Load digit templates (if captured). When present, the NUMBER portion
        # of each code is decided by template matching rather than trusted from
        # Tesseract, since the number (4 vs 6 etc.) is where OCR struggles most.
        self.templates = load_templates()
        if self.templates:
            print(f"Loaded {len(self.templates)} digit templates - using template "
                  f"matching for the number portion.")
        else:
            print("No digit templates found - using OCR for numbers. "
                  "(Run with --capture-digits to build templates.)")

        self.last_match_info = ""

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, crop_bgr):
        with self.lock:
            self._crop = crop_bgr
            self._crop_version += 1

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2)
        self.api.End()

    def _ocr_once(self, gray_img, debug_label=""):
        t0 = time.time()
        self.api.SetImage(array_to_pil(gray_img))
        text = self.api.GetUTF8Text().strip().upper().replace("\n", " ")
        elapsed_ms = (time.time() - t0) * 1000
        return text, elapsed_ms

    def _run(self):
        while not self._stop:
            with self.lock:
                crop = self._crop
                version = self._crop_version
            if crop is None or version == self._last_processed_version:
                time.sleep(0.01)
                continue
            self._last_processed_version = version

            if crop.size == 0:
                continue

            t0 = time.time()
            thresh, inv = preprocess_for_ocr(crop)
            text1, _ = self._ocr_once(thresh)
            candidate = normalize_candidate(text1)
            text2 = ""
            if not candidate:
                # Only try the (slightly costly) second pass on the inverted
                # image if the first one didn't already give a usable code.
                text2, _ = self._ocr_once(inv)
                candidate = normalize_candidate(text2)

            # If we have templates and a candidate, override the NUMBER portion
            # with the template match when it's confident. The 3-letter country
            # code still comes from OCR (which handles letters well); only the
            # number - the part OCR confuses - is replaced.
            match_info = ""
            if candidate and self.templates:
                letters = candidate.split()[0]
                result = match_number(thresh, self.templates)
                if result:
                    best_n, score, second = result
                    margin = score - second
                    match_info = f"tmpl={best_n}({score:.2f},m{margin:.2f})"
                    if score >= TEMPLATE_MIN_SCORE and margin >= TEMPLATE_MIN_MARGIN:
                        candidate = f"{letters} {best_n}"
                    # If not confident, keep the OCR-derived candidate as-is.
            elapsed_ms = (time.time() - t0) * 1000

            self.latest_candidate = candidate
            self.latest_raw = f"'{text1}' / '{text2}'"
            self.last_match_info = match_info
            self.last_ocr_ms = elapsed_ms


# --- Scan mode --------------------------------------------------------------

def run_scan():
    x, y, w, h = load_crop()
    existing_codes = load_existing_codes()
    seen_counts = Counter(existing_codes)
    all_codes = list(existing_codes)  # ordered, for the txt output
    rewrite_txt(all_codes)  # ensure txt exists/matches csv even if script was interrupted before

    cap = open_camera()
    window = "Card Scanner - conveyor mode (press 'q' to quit)"
    cv2.namedWindow(window)

    worker = OcrWorker()

    history = deque(maxlen=HISTORY_LEN)
    state = "ARMED"        # ARMED -> waiting for a confident new read
    locked_code = None
    locked_until = 0.0
    empty_streak = 0

    prev_gray_small = None     # downsized grayscale crop from the previous frame, for motion detection
    still_since = None         # timestamp when the crop became motion-free (None while moving)
    is_still_enough = False    # True once motion-free for >= STILL_SECONDS

    total_scanned = len(existing_codes)

    print("Scan mode running. Show a card, then swap cards freely.")
    print(f"Existing log has {total_scanned} entries in {CSV_PATH}.\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read from webcam.")
                break

            h_frame, w_frame = frame.shape[:2]
            x2, y2 = min(x + w, w_frame), min(y + h, h_frame)
            crop = frame[y:y2, x:x2]

            now = time.time()

            # --- motion gate -------------------------------------------------
            # Downscale + grayscale for a cheap, noise-tolerant motion check.
            # We only want to know "is this crop moving right now", not do
            # anything OCR-quality with it.
            if crop.size > 0:
                small = cv2.resize(crop, (60, 24), interpolation=cv2.INTER_AREA)
                gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                motion_score = crop_motion_score(prev_gray_small, gray_small)
                prev_gray_small = gray_small
            else:
                motion_score = 999.0

            moving = motion_score > MOTION_THRESHOLD

            if moving:
                still_since = None
                is_still_enough = False
            else:
                if still_since is None:
                    still_since = now
                is_still_enough = (now - still_since) >= STILL_SECONDS

            # Keep submitting crops to the OCR worker even while LOCKED -
            # we need this to detect when the card has actually been swapped
            # out (i.e. the crop region stops reading the locked code) so we
            # know when it's safe to re-arm. Skipping submission while
            # locked was the earlier bug: empty_streak/candidate would freeze
            # at whatever they were the instant we locked and never update,
            # so the scanner could get stuck LOCKED forever.
            worker.submit(crop)
            candidate = worker.latest_candidate

            # While ARMED, only let OCR results count toward confirmation once
            # the crop has been motion-free for STILL_SECONDS - this is what
            # stops a card sliding into place (and momentarily showing a
            # half-cropped/blurred code) from ever getting counted at all,
            # instead of relying on bad reads losing a majority vote.
            if state == "ARMED" and not is_still_enough:
                candidate = None

            if state == "ARMED":
                if candidate:
                    history.append(candidate)
                else:
                    history.append(None)
            elif state == "LOCKED":
                # While locked, track whether the crop region still reads the
                # same locked code (card hasn't been swapped yet) or has gone
                # empty/different (card removed or swapped) - that's what
                # lets us know it's safe to re-arm.
                if candidate == locked_code:
                    empty_streak = 0
                else:
                    empty_streak += 1

            # Decide on confirmation: the most common non-None read in the
            # recent window appears at least CONFIRM_FRAMES times. This is a
            # majority vote rather than requiring every single recent frame
            # to match exactly, since OCR can drop/flicker on an occasional
            # read even when the card is held perfectly still.
            confirmed = None
            if state == "ARMED" and len(history) >= CONFIRM_FRAMES:
                non_none = [r for r in history if r is not None]
                if non_none:
                    vote_counts = Counter(non_none)
                    best_code, best_count = vote_counts.most_common(1)[0]
                    if best_count >= CONFIRM_FRAMES:
                        confirmed = best_code

            if confirmed and state == "ARMED":
                state = "LOCKED"
                locked_code = confirmed
                locked_until = now + FLASH_SECONDS
                empty_streak = 0
                seen_counts[confirmed] += 1
                total_scanned += 1
                append_to_csv(confirmed)
                all_codes.append(confirmed)
                rewrite_txt(all_codes)
                beep()
                dup_note = " (DUPLICATE)" if seen_counts[confirmed] > 1 else ""
                print(f"[{total_scanned}] Scanned: {confirmed}{dup_note}")
                history.clear()

            elif state == "LOCKED" and now >= locked_until:
                # Require the box to look "empty/unreadable" for a few frames
                # before re-arming, so a still-present card doesn't double-scan.
                if empty_streak >= EMPTY_FRAMES_TO_REARM:
                    state = "ARMED"
                    locked_code = None
                    history.clear()

            # --- draw UI ---
            display = frame.copy()
            if state == "LOCKED":
                color = (0, 255, 0)  # green
                label = f"GOT IT: {locked_code}"
            elif moving or not is_still_enough:
                color = (0, 165, 255)  # orange - card detected but still settling
                if moving:
                    label = "MOVING..."
                else:
                    remaining = max(0.0, STILL_SECONDS - (now - still_since))
                    label = f"SETTLING... {remaining:.1f}s"
            else:
                color = (0, 255, 255)  # yellow
                label = "SCANNING..."

            cv2.rectangle(display, (x, y), (x2, y2), color, 3)
            cv2.putText(display, label, (x, max(y - 12, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, f"Total scanned: {total_scanned}",
                        (10, h_frame - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            dup_total = sum(c - 1 for c in seen_counts.values() if c > 1)
            cv2.putText(display, f"Duplicates so far: {dup_total}",
                        (10, h_frame - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Debug readout (only with --debug): raw OCR text, recent history,
            # and template-match info, so you can see exactly what's happening
            # if a card isn't locking.
            if DEBUG:
                cv2.putText(display, f"raw OCR: {worker.latest_raw}  ({worker.last_ocr_ms:.0f}ms)  motion={motion_score:.1f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1)
                history_str = " | ".join(h if h else "-" for h in history)
                cv2.putText(display, f"history: {history_str}",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1)
                if worker.last_match_info:
                    cv2.putText(display, worker.last_match_info,
                                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

            cv2.imshow(window, display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nDone. {total_scanned} total scans logged in {CSV_PATH} and {TXT_PATH}.")


def main():
    parser = argparse.ArgumentParser(
        description="Panini World Cup 2026 sticker card-back code scanner")
    parser.add_argument("--calibrate", action="store_true",
                        help="Draw and save the crop box (run this first)")
    parser.add_argument("--capture-digits", action="store_true",
                        help="Capture reference templates for numbers 1-20 from the webcam")
    parser.add_argument("--camera", type=int, default=0, metavar="N",
                        help="Webcam index to use (default 0; try 1, 2, ... if you have multiple)")
    parser.add_argument("--debug", action="store_true",
                        help="Show OCR / history / template-match overlays while scanning")
    args = parser.parse_args()

    global CAMERA_INDEX, DEBUG
    CAMERA_INDEX = args.camera
    DEBUG = args.debug

    if args.calibrate:
        run_calibration()
    elif args.capture_digits:
        run_capture_digits()
    else:
        run_scan()


if __name__ == "__main__":
    main()
