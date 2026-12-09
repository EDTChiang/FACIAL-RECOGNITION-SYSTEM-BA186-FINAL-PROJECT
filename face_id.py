"""
Webcam face-ID matcher (1:N) against a local folder of ID photos.

Stack: OpenCV only (YuNet detector + SFace recognizer). CPU-fast, no dlib/CMake.

Setup:
    pip install opencv-python numpy openpyxl

Folder layout (put it next to this script):
    ids/
        NAME - ID.jpg     <- file name = "Name - ID number" <- or a sub-folder named the same way,
            front.jpg                      with several photos of that person (optional)
            left.jpg

Run:
    python face_id.py            (q / ESC to quit and save to list.xlsx, r to rebuild the gallery)
"""
import csv
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook

# ----------------------------- settings ------------------------------------
GALLERY_DIR = Path("ids")
CACHE_FILE = Path(".gallery_cache.npz")
MODEL_DIR = Path("models")
CAM_INDEX = 0

DETECT_SIZE = (320, 240)   # detection runs on a downscaled frame for speed
MATCH_THRESHOLD = 0.30     # confidence score (cosine similarity) needed to match. Higher = stricter
MARGIN = 0.03              # best match must beat the runner-up (other ID) by this much
VERIFY_SECONDS = 0.2       # keep matching the same person this long -> "VERIFIED"
BANNER_SECONDS = 3.0       # how long the big green VERIFIED bar stays on screen
GRACE_SECONDS = 0.5        # a brief dropout (blink, head turn) won't reset the timer

# Verified people are collected while the camera runs and written to list.xlsx
# when you quit (q / ESC / Ctrl+C). Columns are found by header (Name / ID / Time
# or Date); an empty file gets Name, ID, Time Verified headers.
LOG_FILE = Path(__file__).resolve().parent / "list.xlsx"
LOG_COOLDOWN = 60.0        # don't record the same person again within this many seconds

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "det": ("face_detection_yunet_2023mar.onnx",
            BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "rec": ("face_recognition_sface_2021dec.onnx",
            BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx"),
}
# ---------------------------------------------------------------------------


def ensure_models():
    MODEL_DIR.mkdir(exist_ok=True)
    paths = {}
    for key, (name, url) in MODELS.items():
        p = MODEL_DIR / name
        if not p.exists() or p.stat().st_size < 100_000:
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, p)
        paths[key] = str(p)
    return paths


def embed(recognizer, img, face_row):
    """Aligned, L2-normalised 128-d embedding for one detected face."""
    aligned = recognizer.alignCrop(img, face_row)
    f = recognizer.feature(aligned).flatten().astype(np.float32)
    return f / (np.linalg.norm(f) + 1e-9)


def label_of(path: Path) -> str:
    return path.parent.name if path.parent != GALLERY_DIR else path.stem


def parse_label(label: str):
    """'Ethan Chiang - 2024XXXX' -> ('Ethan Chiang', '2024XXXX')."""
    if " - " in label:
        name, id_no = label.rsplit(" - ", 1)
        return name.strip(), id_no.strip()
    return label.strip(), ""


def write_log(entries):
    """Append all (label, datetime) entries to LOG_FILE in a single save (called on exit)."""
    if not entries:
        print("No one was verified - nothing to save.")
        return
    try:
        if LOG_FILE.exists():
            wb = load_workbook(LOG_FILE)
            ws = wb.active
        else:
            wb = Workbook()
            ws = wb.active

        headers = [str(c.value or "") for c in ws[1]]
        if not any(h.strip() for h in headers):              # empty sheet -> add headers
            headers = ["Name", "ID", "Time Verified"]
            for i, h in enumerate(headers, 1):
                ws.cell(row=1, column=i, value=h)
            for col, width in zip("ABC", (28, 16, 22)):
                ws.column_dimensions[col].width = width

        def col_for(words):
            for i, h in enumerate(headers, 1):
                if set(re.findall(r"[a-z]+", h.lower())) & words:
                    return i
            return None

        cols = {"name": col_for({"name"}), "id": col_for({"id", "number"}),
                "time": col_for({"time", "date", "timestamp", "verified"})}
        if not any(cols.values()):                            # unknown layout -> A, B, C
            cols = {"name": 1, "id": 2, "time": 3}

        row = ws.max_row + 1
        for label, stamp in entries:
            name, id_no = parse_label(label)
            for key, value in (("name", name), ("id", id_no), ("time", stamp)):
                if cols[key]:
                    cell = ws.cell(row=row, column=cols[key], value=value)
                    if key == "time":
                        cell.number_format = "yyyy-mm-dd hh:mm:ss"
            row += 1
        wb.save(LOG_FILE)
        print(f"Saved {len(entries)} verification(s) to {LOG_FILE.name}")
    except Exception as e:   # e.g. file locked or unwritable: never lose the data
        backup = LOG_FILE.with_name(f"unsaved_{datetime.now():%Y%m%d_%H%M%S}.csv")
        with open(backup, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Name", "ID", "Time Verified"])
            for label, stamp in entries:
                w.writerow([*parse_label(label), stamp])
        print(f"Could not write {LOG_FILE.name} ({e}). Saved to {backup.name} instead.")


def ping():
    """Audible ping when someone is verified."""
    if sys.platform == "darwin":
        subprocess.Popen(["afplay", "/System/Library/Sounds/Ping.aiff"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("\a", end="", flush=True)


def draw_check(img, x, y, size, color, thick):
    """Draw a check mark whose top-left corner is (x, y)."""
    pts = np.array([[x, y + size * 0.55], [x + size * 0.35, y + size * 0.9],
                    [x + size, y + size * 0.1]], np.int32)
    cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)


def build_gallery(detector, recognizer, force=False):
    """Returns (embeddings [N,128], labels [N]). Cached; only rebuilt when files change."""
    if not GALLERY_DIR.exists():
        sys.exit(f"Folder '{GALLERY_DIR}' not found. Create it and add ID photos.")

    files = sorted(p for p in GALLERY_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        sys.exit(f"No images found in '{GALLERY_DIR}'.")
    sig = np.array([f"{p}|{p.stat().st_mtime_ns}|{p.stat().st_size}" for p in files])

    if CACHE_FILE.exists() and not force:
        data = np.load(CACHE_FILE, allow_pickle=False)
        if np.array_equal(data["sig"], sig):
            print(f"Loaded {len(data['labels'])} cached face(s).")
            return data["emb"], data["labels"]

    embs, labels = [], []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  skip (unreadable): {p}")
            continue
        h, w = img.shape[:2]
        s = 640 / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)))
            h, w = img.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)
        if faces is None:
            print(f"  skip (no face found): {p}")
            continue
        face = max(faces, key=lambda r: r[2] * r[3])  # largest face
        embs.append(embed(recognizer, img, face))
        labels.append(label_of(p))

    if not embs:
        sys.exit("No usable faces in the gallery.")
    emb = np.vstack(embs).astype(np.float32)
    lab = np.array(labels)
    np.savez(CACHE_FILE, sig=sig, emb=emb, labels=lab)
    print(f"Enrolled {len(lab)} face(s) for {len(set(labels))} ID(s).")
    return emb, lab


def best_match(gallery, labels, e):
    """One matrix-vector product scores the face against the WHOLE gallery at once."""
    sims = gallery @ e
    i = int(np.argmax(sims))
    best = float(sims[i])
    others = sims[labels != labels[i]]
    second = float(others.max()) if others.size else -1.0
    ok = best >= MATCH_THRESHOLD and (best - second) >= MARGIN
    return labels[i], best, ok


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if sys.platform == "win32" \
        else cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the freshest frame
    if not cap.isOpened():
        sys.exit("Could not open webcam. Try another CAM_INDEX.")
    return cap


def main(pending):
    paths = ensure_models()
    detector = cv2.FaceDetectorYN.create(paths["det"], "", DETECT_SIZE,
                                         score_threshold=0.85, nms_threshold=0.3, top_k=10)
    recognizer = cv2.FaceRecognizerSF.create(paths["rec"], "")
    gallery, labels = build_gallery(detector, recognizer)

    cap = open_camera()
    first_seen, last_seen, last_logged = {}, {}, {}   # per-person timers (keyed by label)
    banner = None                # (label, time) of the most recent verification
    fps, t_prev = 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        sx, sy = W / DETECT_SIZE[0], H / DETECT_SIZE[1]

        small = cv2.resize(frame, DETECT_SIZE)
        detector.setInputSize(DETECT_SIZE)
        _, faces = detector.detect(small)

        if faces is not None:
            for idx, f in enumerate(faces):
                f = f.copy()
                f[0:14:2] *= sx      # x, w, and landmark x's -> full-frame coords
                f[1:14:2] *= sy      # y, h, and landmark y's
                x, y, w, h = map(int, f[:4])

                label, score, matched = best_match(gallery, labels, embed(recognizer, frame, f))

                t = time.perf_counter()
                elapsed, verified = 0.0, False
                if matched:
                    if label not in last_seen or t - last_seen[label] > GRACE_SECONDS:
                        first_seen[label] = t            # (re)start the 2-second clock
                    last_seen[label] = t
                    elapsed = t - first_seen[label]
                    verified = elapsed >= VERIFY_SECONDS
                    if verified and t - last_logged.get(label, -1e9) >= LOG_COOLDOWN:
                        last_logged[label] = t
                        pending.append((label, datetime.now().replace(microsecond=0)))
                        banner = (label, t)
                        ping()

                # green = verified, orange = matching in progress, red = unknown
                color = (0, 200, 0) if verified else ((0, 165, 255) if matched else (0, 0, 220))

                # frame around the face
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 6 if verified else 3)

                # banner directly UNDER the face: name, ID number, score
                if matched:
                    name, id_no = parse_label(label)
                    lines = [name] + ([f"ID: {id_no}"] if id_no else [])
                    lines.append("VERIFIED" if verified
                                 else f"Verifying {min(elapsed, VERIFY_SECONDS):.1f}/{VERIFY_SECONDS:.1f}s")
                else:
                    near, _ = parse_label(label)         # closest person in the gallery
                    lines = ["Unknown", f"closest: {near}",
                             f"score {score:.2f} (need {MATCH_THRESHOLD:.2f})"]

                font, scale, thick, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2, 6
                sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t in lines]
                line_h = max(s[1] for s in sizes) + pad
                bw = max(max(s[0] for s in sizes) + 2 * pad, w)
                bh = line_h * len(lines) + pad
                bx = max(0, min(x, W - bw))
                by = min(y + h, H - bh)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, -1)
                for k, t in enumerate(lines):
                    cv2.putText(frame, t, (bx + pad, by + line_h * (k + 1)),
                                font, scale, (255, 255, 255), thick)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:.0f} FPS", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if banner is not None:
            age = now - banner[1]
            if age < 0.5:                                    # quick green flash
                a = 0.35 * (1 - age / 0.5)
                tint = np.full_like(frame, (0, 200, 0))
                cv2.addWeighted(tint, a, frame, 1 - a, 0, frame)
            if age < BANNER_SECONDS:                         # big VERIFIED bar across the top
                name, id_no = parse_label(banner[0])
                cv2.rectangle(frame, (0, 0), (W, 64), (0, 170, 0), -1)
                draw_check(frame, 16, 14, 36, (255, 255, 255), 6)
                cv2.putText(frame, "VERIFIED", (66, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 255, 255), 3)
                cv2.putText(frame, f"{name}  {id_no}".strip(), (240, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Face ID", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            gallery, labels = build_gallery(detector, recognizer, force=True)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    verified = []
    try:
        main(verified)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        write_log(verified)       # appended to list.xlsx when the program exits
