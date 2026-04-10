"""
employee_attendance_mysql_db.py

Realtime attendance (line crossing) using InsightFace.
Embeddings loaded from MySQL. Attendance saved directly into MySQL (no CSV).
Also optionally posts to FastAPI endpoint for external sync.

Simpan sebagai: employee_attendance_mysql_db.py
Jalankan: python employee_attendance_mysql_db.py
"""

import time
import cv2
import numpy as np
from numpy.linalg import norm
from datetime import datetime
from insightface.app import FaceAnalysis
from collections import defaultdict
import pymysql
import requests

# ============================
# CONFIG
# ============================
VIDEO_SOURCE = 0
LINE_Y = 300
COOLDOWN = 5
DETECT_THRESHOLD = 0.30
SHOW_DEBUG = True

# FastAPI endpoint (optional; bisa kosong jika tidak mau POST)
API_URL = "http://127.0.0.1:8000/api/attendance"  # tetap dipanggil, bisa dikosongkan

# MySQL config (XAMPP default)
DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASS = ""            # isi jika ada password
DB_NAME = "face_attendance"

# ============================
# HELPERS: MySQL connection & functions
# ============================
def get_db_conn():
    return pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME,
        charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True
    )

def load_embeddings_from_mysql():
    """
    Load embeddings from MySQL and return dict: name -> normalized numpy vector (float32)
    Expects embeddings table with BLOB float32 bytes, joined to employees.name.
    """
    db_map = {}
    conn = get_db_conn()
    try:
        with conn.cursor() as cur:
            sql = """
            SELECT e.embedding AS embedding_blob, emp.name AS emp_name
            FROM embeddings e
            LEFT JOIN employees emp ON emp.id = e.employee_id
            WHERE e.embedding IS NOT NULL
            """
            cur.execute(sql)
            rows = cur.fetchall()

        for r in rows:
            blob = r["embedding_blob"]
            name = r["emp_name"] or "Unknown"
            try:
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.size == 0:
                    continue
                vec = vec / np.linalg.norm(vec)
                db_map[name] = vec.astype(np.float32)
            except Exception as ex:
                print("[LOAD EMB] gagal konversi embedding untuk", name, ":", ex)
    finally:
        conn.close()
    return db_map

def find_employee_id_by_name(conn, name):
    """
    Try to find employees.id by employees.name.
    Returns integer id or None.
    """
    if not name:
        return None
    with conn.cursor() as cur:
        sql = "SELECT id FROM employees WHERE name = %s LIMIT 1"
        cur.execute(sql, (name,))
        r = cur.fetchone()
        if r:
            return int(r["id"])
    return None

def save_attendance_mysql(emp_name, score=None, source="line_crossing"):
    """
    Insert attendance record into attendance table.
    If employee exists (match by name), sets employee_id, else NULL.
    """
    try:
        conn = get_db_conn()
        try:
            employee_id = find_employee_id_by_name(conn, emp_name)
            with conn.cursor() as cur:
                sql = """
                INSERT INTO attendance (employee_id, emp_name, score, source)
                VALUES (%s, %s, %s, %s)
                """
                cur.execute(sql, (employee_id, emp_name, float(score) if score is not None else None, source))
                # autocommit=True ensures commit
            if SHOW_DEBUG:
                print(f"[DB] attendance saved -> {emp_name} (id={employee_id}) score={score}")
        finally:
            conn.close()
    except Exception as e:
        print("[DB ERROR] gagal menyimpan attendance:", e)

# ============================
# Optional: post to FastAPI (keep for backward compatibility)
# ============================
def post_attendance_api(emp_id=None, name=None, score=None, source="line_crossing"):
    if not API_URL:
        return
    data = {"name": name, "score": score, "source": source}
    if emp_id:
        data["emp_id"] = emp_id
    try:
        r = requests.post(API_URL, data=data, timeout=2.5)
        if r.status_code == 200:
            if SHOW_DEBUG:
                print(f"[API] posted attendance for {name}")
        else:
            print("[API] status", r.status_code, r.text)
    except Exception as e:
        print("[API ERROR]", e)

# ============================
# Load embeddings (initial)
# ============================
print("Loading embeddings from MySQL...")
db = load_embeddings_from_mysql()
print("Loaded names:", list(db.keys()))

# If you want the index auto-refresh while running (to pick up new enrollments),
# we'll start a background refresher thread.
import threading

def refresh_loop(interval=20):
    global db
    while True:
        try:
            new_db = load_embeddings_from_mysql()
            # optional: simple check to avoid replacing when identical
            if set(new_db.keys()) != set(db.keys()):
                db = new_db
                print("[REFRESH] embeddings updated:", list(db.keys()))
        except Exception as e:
            print("[REFRESH ERROR]", e)
        time.sleep(interval)

threading.Thread(target=refresh_loop, args=(20,), daemon=True).start()

# ============================
# Recognize function (same as lama)
# ============================
def recognize(face, threshold=DETECT_THRESHOLD):
    emb = face.normed_embedding
    best_name = "unknown"
    best_score = -1.0

    for name, db_emb in db.items():
        try:
            score = float(np.dot(emb, db_emb))
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < threshold:
        return "unknown", best_score
    return best_name, best_score

# ============================
# Init states & camera & model
# ============================
last_seen = {}
prev_cy = {}
status = {}
ATTENDANCES = []   # keep in-memory log (optional)
daily_attendance = {}

cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("ERROR: kamera tidak bisa dibuka")
    exit()

print("Loading InsightFace: buffalo_sc (high accuracy)...")
app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=0, det_size=(1024, 1024))
print("Model loaded. System ready. Tekan 'q' untuk berhenti.")

# ============================
# MAIN LOOP
# ============================
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        h, w = frame.shape[:2]
        cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (0, 255, 0), 2)

        faces = app.get(frame)
        now = time.time()
        today = datetime.now().strftime("%Y-%m-%d")

        if today not in daily_attendance:
            daily_attendance[today] = set()

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cy = int((y1 + y2) / 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            name, score = recognize(face)
            cv2.putText(frame, f"{name} ({score:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if SHOW_DEBUG:
                print(f"[DEBUG] {name} | score={score:.3f} | cy={cy}")

            if name == "unknown":
                # update prev positions for unknowns as well (optional)
                continue

            # init tracking state
            if name not in prev_cy:
                prev_cy[name] = cy
            if name not in status:
                status[name] = "above"

            # LINE CROSSING detection (atas -> bawah)
            if status[name] == "above" and prev_cy[name] < LINE_Y and cy > LINE_Y:
                # init set for today already done above
                if name not in daily_attendance[today]:
                    if name not in last_seen or now - last_seen[name] > COOLDOWN:
                        daily_attendance[today].add(name)
                        last_seen[name] = now

                        timestamp = time.ctime(now)
                        ATTENDANCES.append((name, timestamp))
                        print(f"\n[HADIR] {name} pada {timestamp}")

                        # -------------------------
                        # SIMPAN KE MySQL (attendance)
                        # -------------------------
                        save_attendance_mysql(emp_name=name, score=score, source="line_crossing")

                        # -------------------------
                        # POST KE FASTAPI (opsional)
                        # -------------------------
                        # If you want external sync, keep this. Otherwise comment out.
                        post_attendance_api(name=name, score=score, source="line_crossing")

                status[name] = "below"

            # reset ketika kembali ke atas
            if status[name] == "below" and cy < LINE_Y:
                status[name] = "above"

            prev_cy[name] = cy

        # show
        try:
            cv2.imshow("Realtime Attendance (MySQL)", frame)
        except Exception:
            pass

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Stopping. In-memory ATTENDANCES count:", len(ATTENDANCES))
    print("Program selesai.")
