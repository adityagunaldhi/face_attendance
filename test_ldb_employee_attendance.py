# realtime_attendance_high_accuracy.py
import time
import csv
import cv2
import numpy as np
from numpy.linalg import norm
from datetime import datetime
from insightface.app import FaceAnalysis

# -----------------------------
# CONFIG (Increased Accuracy)
# -----------------------------
VIDEO_SOURCE = 0
LINE_Y = 300
COOLDOWN = 5
DETECT_THRESHOLD = 0.30
OUTPUT_CSV = "attendance.csv"
SHOW_DEBUG = True

# -----------------------------
# Load High-Accuracy Model
# -----------------------------
print("Loading high-accuracy model: buffalo_sc ...")
app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=0, det_size=(1024, 1024))
print("Model loaded.")

# -----------------------------
# Load Database
# -----------------------------
db = np.load("db_mahasiswa.npy", allow_pickle=True).item()
print("Database loaded:", list(db.keys()))

def recognize(face, threshold=DETECT_THRESHOLD):
    emb = face.normed_embedding
    best_name = "unknown"
    best_score = -1.0

    for name, db_emb in db.items():
        score = float(np.dot(emb, db_emb))
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < threshold:
        return "unknown", best_score
    return best_name, best_score


# -----------------------------
# Attendance State
# -----------------------------
last_seen = {}
prev_cy = {}
status = {}
ATTENDANCES = []

# NEW: attendance harian
daily_attendance = {}  # {"YYYY-MM-DD": set(["name, "name"])}


# -----------------------------
# Video Capture
# -----------------------------
cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("ERROR: tidak bisa membuka kamera")
    raise SystemExit

print("Realtime system ready. Tekan 'q' untuk berhenti.")

# -----------------------------
# MAIN LOOP
# -----------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame tidak tersedia.")
            break

        h, w = frame.shape[:2]
        cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (0, 255, 0), 2)

        faces = app.get(frame)

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cy = int((y1 + y2) / 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            name, score = recognize(face)
            cv2.putText(frame, f"{name} ({score:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if SHOW_DEBUG:
                print(f"[DEBUG] {name} | {score:.3f} | cy={cy}")

            if name == "unknown":
                continue

            # Init state
            if name not in prev_cy:
                prev_cy[name] = cy
            if name not in status:
                status[name] = "above"

            # ------------------------------
            # CROSSING: ATAS → BAWAH
            # ------------------------------
            if status[name] == "above" and prev_cy[name] < LINE_Y and cy > LINE_Y:

                now = time.time()
                today = datetime.now().strftime("%Y-%m-%d")

                # init attendance hari ini
                if today not in daily_attendance:
                    daily_attendance[today] = set()

                # 1x per hari CHECK
                if name not in daily_attendance[today]:

                    # cooldown check
                    if name not in last_seen or now - last_seen[name] > COOLDOWN:

                        daily_attendance[today].add(name)
                        last_seen[name] = now

                        timestamp = time.ctime(now)
                        ATTENDANCES.append((name, timestamp))
                        print(f"[HADIR] {name} pada {timestamp}")

                status[name] = "below"

            # ------------------------------
            # Reset ketika kembali ke atas
            # ------------------------------
            if status[name] == "below" and cy < LINE_Y:
                status[name] = "above"

            prev_cy[name] = cy

        # show
        try:
            cv2.imshow("Realtime Attendance (High Accuracy)", frame)
        except:
            print("imshow error")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


finally:
    cap.release()
    cv2.destroyAllWindows()

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "timestamp"])
        for row in ATTENDANCES:
            writer.writerow(row)

    print("Attendance saved to:", OUTPUT_CSV)
