import os
import sys
import shutil
import cv2
import time
from multiprocessing import Pool, cpu_count

# ================= CONFIG =================
SOURCE_DIR = r"F:\Master backup\Rons Multi-media\Photo and video album\Photos"
DEST_DIR   = r"W:\Photos with faces"

FILE_LIST = os.path.join(DEST_DIR, "_file_list.txt")

SINGLE_FILE = os.path.join(DEST_DIR, "faces_single.txt")
GROUP_FILE  = os.path.join(DEST_DIR, "faces_group.txt")
NO_FACE_FILE = os.path.join(DEST_DIR, "no_faces.txt")

PROCESSED_FILE = os.path.join(DEST_DIR, "_processed_detect.txt")
ERROR_LOG = os.path.join(DEST_DIR, "errors.txt")

MODEL_PATH = "face_detection_yunet_2023mar.onnx"

BAR_WIDTH = 20
UPDATE_EVERY = 10
FLUSH_EVERY = 200

WORKERS = min(6, cpu_count())
CHUNKSIZE = 50
STALL_WARNING_SEC = 20
# =========================================

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

# ================= STATUS (NO SCROLL) =================
def status(msg):
    sys.stdout.write("\r" + msg[:140].ljust(140))
    sys.stdout.flush()

# ================= SAFE WRITE =================
def safe_append(file_path, lines, retries=3):
    if not lines:
        return

    for _ in range(retries):
        try:
            with open(file_path, "a", encoding="utf-8", errors="ignore") as f:
                f.write("\n".join(lines) + "\n")
            return
        except Exception:
            time.sleep(0.5)

    status(f"[WARN] write fail: {os.path.basename(file_path)}")

# ================= HELPERS =================
def load_processed():
    if not os.path.exists(PROCESSED_FILE):
        return set()
    with open(PROCESSED_FILE, "r", encoding="utf-8", errors="ignore") as f:
        return set(line.strip() for line in f)

def is_image_file(path):
    return os.path.splitext(path)[1].lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".heic"]

def progress_line(processed, total, start, faces, nofaces, last_progress):
    percent = processed / total if total else 0
    filled = int(BAR_WIDTH * percent)
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)

    elapsed = time.time() - start
    speed = processed / elapsed if elapsed > 0 else 0
    eta = int((total - processed) / speed) if speed > 0 else 0

    stalled = (time.time() - last_progress) > STALL_WARNING_SEC
    stall_msg = " ⚠" if stalled else ""

    return f"[RUN] [{bar}] {percent*100:4.1f}% {processed}/{total} F:{faces} N:{nofaces} {speed:.1f}/s ETA:{eta}s{stall_msg}"

# ================= WORKER =================
def init_worker():
    global detector
    detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320))

def analyze_worker(path):
    try:
        if not is_image_file(path):
            return (path, 0)

        img = cv2.imread(path)
        if img is None:
            return (path, 0)

        h, w = img.shape[:2]

        scale = 320 / max(h, w)
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale)

        detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = detector.detect(img)

        return (path, 0 if faces is None else len(faces))

    except Exception:
        return (path, -1)

# ================= DETECT =================
def detect_faces():
    if not os.path.exists(FILE_LIST):
        print("ERROR: file list not found.")
        return

    if not os.path.exists(MODEL_PATH):
        print("ERROR: ONNX model not found.")
        return

    status("[INIT] Loading file list...")
    with open(FILE_LIST, "r") as f:
        files = [line.strip() for line in f]

    status("[INIT] Loading processed...")
    processed_set = load_processed()

    status("[INIT] Filtering remaining...")
    remaining = [f for f in files if f not in processed_set]

    total = len(remaining)
    status(f"[INIT] Remaining: {total}")
    time.sleep(0.3)

    processed = 0
    faces = 0
    nofaces = 0

    start = time.time()
    last_progress = time.time()

    single_buf = []
    group_buf = []
    noface_buf = []
    processed_buf = []
    error_buf = []

    def flush():
        safe_append(SINGLE_FILE, single_buf)
        safe_append(GROUP_FILE, group_buf)
        safe_append(NO_FACE_FILE, noface_buf)
        safe_append(PROCESSED_FILE, processed_buf)
        safe_append(ERROR_LOG, error_buf)

        single_buf.clear()
        group_buf.clear()
        noface_buf.clear()
        processed_buf.clear()
        error_buf.clear()

    status(f"[INIT] Starting {WORKERS} workers...")

    with Pool(WORKERS, initializer=init_worker) as pool:
        for path, face_count in pool.imap_unordered(analyze_worker, remaining, chunksize=CHUNKSIZE):

            last_progress = time.time()

            if face_count == -1:
                error_buf.append(path)
                processed_buf.append(path)
                processed += 1
                continue

            if face_count > 0:
                faces += 1
                (single_buf if face_count == 1 else group_buf).append(path)
            else:
                nofaces += 1
                noface_buf.append(path)

            processed_buf.append(path)
            processed += 1

            if processed % FLUSH_EVERY == 0:
                flush()

            if processed % UPDATE_EVERY == 0 or processed == total:
                status(progress_line(processed, total, start, faces, nofaces, last_progress))

    flush()
    status("[DONE] Detection complete.\n")

# ================= COPY =================
def build_dest_path(src, subfolder):
    rel = os.path.relpath(src, SOURCE_DIR)
    return os.path.join(DEST_DIR, subfolder, rel)

def safe_copy(src, dest):
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            shutil.copy2(src, dest)
    except:
        pass

def copy_faces():
    print("\nCopying face files...\n")

    for file, subfolder in [
        (SINGLE_FILE, "single_person"),
        (GROUP_FILE, "group_photos")
    ]:
        if not os.path.exists(file):
            continue

        with open(file) as f:
            lines = [l.strip() for l in f]

        total = len(lines)

        for i, path in enumerate(lines, 1):
            safe_copy(path, build_dest_path(path, subfolder))

            if i % UPDATE_EVERY == 0:
                percent = i / total
                bar = "#" * int(BAR_WIDTH * percent) + "-" * (BAR_WIDTH - int(BAR_WIDTH * percent))
                sys.stdout.write("\r" + f"[COPY] [{bar}] {percent*100:4.1f}% {i}/{total}".ljust(100))
                sys.stdout.flush()

    print("\nCopy faces complete.")

def copy_no_faces():
    print("\nCopying no-face files...\n")

    if not os.path.exists(NO_FACE_FILE):
        return

    DEST = os.path.join(DEST_DIR, "no_faces_review")

    with open(NO_FACE_FILE) as f:
        lines = [l.strip() for l in f]

    total = len(lines)

    for i, path in enumerate(lines, 1):
        dest = os.path.join(DEST, os.path.basename(path))
        safe_copy(path, dest)

        if i % UPDATE_EVERY == 0:
            percent = i / total
            bar = "#" * int(BAR_WIDTH * percent) + "-" * (BAR_WIDTH - int(BAR_WIDTH * percent))
            sys.stdout.write("\r" + f"[COPY] [{bar}] {percent*100:4.1f}% {i}/{total}".ljust(100))
            sys.stdout.flush()

    print("\nCopy no-faces complete.")

# ================= MAIN =================
def main():
    if len(sys.argv) != 2:
        print("Usage: faceRecon.py -detectFaces | -copyFaces | -copyNoFaces")
        return

    if sys.argv[1] == "-detectFaces":
        detect_faces()
    elif sys.argv[1] == "-copyFaces":
        copy_faces()
    elif sys.argv[1] == "-copyNoFaces":
        copy_no_faces()

if __name__ == "__main__":
    main()