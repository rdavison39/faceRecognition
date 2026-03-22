import os
import sys
import cv2
import time
import threading
from queue import Queue
from multiprocessing import Pool

# ================= CONFIG =================
SOURCE_ROOT = r"C:\Users\ronal\Downloads\Sonya iCloud Photos"
OUTPUT_DIR = os.path.join(SOURCE_ROOT, "output")

FILE_LIST = os.path.join(OUTPUT_DIR, "_file_list.txt")

SINGLE_FILE = os.path.join(OUTPUT_DIR, "faces_single.txt")
GROUP_FILE  = os.path.join(OUTPUT_DIR, "faces_group.txt")
NO_FACE_FILE = os.path.join(OUTPUT_DIR, "no_faces.txt")

PROCESSED_FILE = os.path.join(OUTPUT_DIR, "_processed_detect.txt")
ERROR_LOG = os.path.join(OUTPUT_DIR, "errors.txt")

MODEL_PATH = "face_detection_yunet_2023mar.onnx"

BAR_WIDTH = 30
UPDATE_INTERVAL = 0.5
FLUSH_EVERY = 300

WORKERS = 2
CHUNKSIZE = 80
PREFETCH_SIZE = 600

USE_GRAYSCALE = True
# =========================================

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

# ================= STATUS =================
def status(msg):
    width = 110
    sys.stdout.write("\r" + msg[:width].ljust(width))
    sys.stdout.flush()

# ================= FORMAT TIME =================
def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02}:{m:02}:{s:02}"

# ================= MAKE LIST =================
def make_list():
    print("\n[START] Building file list...")

    print(f"[INFO] SOURCE_ROOT: {SOURCE_ROOT}")
    print(f"[INFO] OUTPUT_DIR : {OUTPUT_DIR}")

    if not os.path.exists(SOURCE_ROOT):
        print("[ERROR] SOURCE_ROOT does not exist!")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".heic"}

    count = 0
    start = time.time()

    scanned_dirs = 0
    skipped_dirs = 0

    sample_files = []

    with open(FILE_LIST, "w", encoding="utf-8") as out:
        for root, dirs, files in os.walk(SOURCE_ROOT):
            scanned_dirs += 1

            # skip output dir to avoid recursion
            if root.startswith(OUTPUT_DIR):
                skipped_dirs += 1
                continue

            if scanned_dirs % 100 == 0:
                status(f"[SCAN] dirs:{scanned_dirs} files:{count}")

            for name in files:
                ext = os.path.splitext(name)[1].lower()

                if ext in image_ext:
                    full_path = os.path.join(root, name)
                    out.write(full_path + "\n")
                    count += 1

                    if len(sample_files) < 5:
                        sample_files.append(full_path)

                    if count % 1000 == 0:
                        elapsed = time.time() - start
                        rate = count / elapsed if elapsed > 0 else 0
                        status(f"[LIST] {count} files ({rate:5.1f} files/sec)")

    print("\n[SUMMARY]")
    print(f"  Directories scanned : {scanned_dirs}")
    print(f"  Directories skipped : {skipped_dirs}")
    print(f"  Images found        : {count}")
    print(f"  File list           : {FILE_LIST}")

    if count == 0:
        print("\n[WARNING] No image files found.")
        print("Possible causes:")
        print("  - Wrong SOURCE_ROOT path")
        print("  - Unsupported extensions")
        print("  - Files not actually present locally (e.g. iCloud placeholders)")
    else:
        print("\n[EXAMPLES]")
        for f in sample_files:
            print(f"  {f}")

    print("\n[DONE] File list creation complete\n")

# ================= SAFE WRITE =================
def safe_append(file_path, lines):
    if not lines:
        return
    try:
        with open(file_path, "a", encoding="utf-8", errors="ignore") as f:
            f.write("\n".join(lines) + "\n")
    except:
        pass

# ================= GROUP FILES =================
def group_by_directory(files):
    grouped = {}
    for f in files:
        d = os.path.dirname(f)
        grouped.setdefault(d, []).append(f)
    return grouped

# ================= PREFETCH =================
def prefetch_worker(grouped_files, q):
    for folder in sorted(grouped_files.keys()):
        for path in grouped_files[folder]:
            try:
                if USE_GRAYSCALE:
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                else:
                    img = cv2.imread(path)

                if img is None:
                    q.put((path, None))
                    continue

                img = cv2.resize(img, (320, 320))

                if USE_GRAYSCALE:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

                q.put((path, img))

            except:
                q.put((path, None))

    q.put(None)

# ================= WORKER =================
def init_worker():
    global detector
    detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320))


def analyze_worker(item):
    path, img = item
    try:
        if img is None:
            return (path, 0)

        detector.setInputSize((320, 320))
        _, faces = detector.detect(img)

        return (path, 0 if faces is None else len(faces))

    except:
        return (path, -1)

# ================= PROGRESS =================
def progress_line(processed, total, start, faces, nofaces, qsize):
    percent = processed / total if total else 0
    filled = int(BAR_WIDTH * percent)
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)

    elapsed = time.time() - start
    speed = processed / elapsed if elapsed > 0 else 0

    remaining = total - processed
    eta = remaining / speed if speed > 0 else 0

    return (
        f"[RUN] [{bar}] {percent*100:5.1f}% "
        f"{processed}/{total} F:{faces} N:{nofaces} "
        f"{speed:5.1f} img/sec ETA:{format_time(eta)} Q:{qsize}"
    )

# ================= DETECT =================
def detect_faces():
    status("[INIT] Preparing file list...")

    if not os.path.exists(FILE_LIST):
        print("\nFile list missing. Run -makeList first.")
        return

    with open(FILE_LIST, "r") as f:
        files = [line.strip() for line in f]

    processed_set = set()
    if os.path.exists(PROCESSED_FILE):
        with open(PROCESSED_FILE) as f:
            processed_set = set(l.strip() for l in f)

    remaining = [f for f in files if f not in processed_set]
    grouped = group_by_directory(remaining)

    total = len(remaining)
    status(f"[INIT] Remaining: {total}")
    time.sleep(0.3)

    processed = faces = nofaces = 0
    start = time.time()
    last_update = 0

    single_buf, group_buf, noface_buf = [], [], []
    processed_buf, error_buf = [], []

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

    q = Queue(maxsize=PREFETCH_SIZE)
    threading.Thread(target=prefetch_worker, args=(grouped, q), daemon=True).start()

    status(f"[INIT] Running ({WORKERS} workers)...")

    pool = Pool(WORKERS, initializer=init_worker)
    batch = []

    while True:
        item = q.get()
        if item is None:
            break

        batch.append(item)

        if len(batch) >= CHUNKSIZE:
            results = pool.map(analyze_worker, batch)

            for path, face_count in results:
                if face_count == -1:
                    error_buf.append(path)
                elif face_count > 0:
                    faces += 1
                    (single_buf if face_count == 1 else group_buf).append(path)
                else:
                    nofaces += 1
                    noface_buf.append(path)

                processed_buf.append(path)
                processed += 1

            batch.clear()

            if processed % FLUSH_EVERY == 0:
                flush()

            if time.time() - last_update > UPDATE_INTERVAL:
                status(progress_line(processed, total, start, faces, nofaces, q.qsize()))
                last_update = time.time()

    flush()
    pool.close()
    pool.join()

    status("[DONE] Detection complete.\n")

# ================= MAIN =================
def main():
    if len(sys.argv) != 2:
        print("Usage:")
        print("  faceRecon.py -makeList")
        print("  faceRecon.py -detectFaces")
        return

    cmd = sys.argv[1]

    if cmd == "-makeList":
        make_list()
    elif cmd == "-detectFaces":
        detect_faces()
    else:
        print("Invalid option.")

if __name__ == "__main__":
    main()
