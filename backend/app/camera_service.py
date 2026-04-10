# backend/app/camera_service.py
import cv2
import time
import threading
import numpy as np
from datetime import datetime
import pymysql
import requests
from app.crud import has_attendance_today

from insightface.app import FaceAnalysis

# ---------- CONFIG (samakan dengan yang di file utama) ----------
VIDEO_SOURCE = 0
LINE_Y = 300
COOLDOWN = 5
DETECT_THRESHOLD = 0.30
SHOW_DEBUG = True
ROOM_NAME = "B218"

API_URL = "http://127.0.0.1:8000/api/attendance"

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASS = ""
DB_NAME = "face_attendance"

# ---------- GLOBALS (dipakai oleh main.py routes) ----------
RUN_CAMERA = False          # flag untuk start/stop detection loop
THREAD = None               # thread object
_latest_frame_jpeg = None   # latest JPEG frame (bytes) untuk streaming
_lock = threading.Lock()    # lock untuk frame access

# Embeddings cache (name -> vector)
_db_embeddings = {}

# Face model singleton
_face_app = None

# State tracking per-name
_last_seen = {}
_prev_cy = {}
_status = {}
_daily_attendance = {}

# ===========================
# DB helpers (pymysql)
# ===========================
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

def find_employee_id_by_name(conn, name):
    if not name:
        return None
    with conn.cursor() as cur:
        sql = "SELECT id FROM employees WHERE name = %s LIMIT 1"
        cur.execute(sql, (name,))
        r = cur.fetchone()
        if r:
            return int(r["id"])
    return None

def save_attendance_mysql(emp_name, score=None, source="line_crossing", room=None):
    try:
        conn = get_db_conn()
        try:
            employee_id = find_employee_id_by_name(conn, emp_name)
            with conn.cursor() as cur:
                sql = """
                INSERT INTO attendance (employee_id, emp_name, score, source, room)
                VALUES (%s, %s, %s, %s, %s)
                """
                cur.execute(sql, (employee_id, emp_name, float(score) if score is not None else None, source, room))
            if SHOW_DEBUG:
                print(f"[DB] attendance saved -> {emp_name} (id={employee_id}) score={score}")
        finally:
            conn.close()
    except Exception as e:
        print("[DB ERROR] gagal menyimpan attendance:", e)

def post_attendance_api(emp_id=None, name=None, score=None, source="line_crossing"):
    if not API_URL:
        return
    data = {"name": name, "score": score, "source": source}
    if emp_id:
        data["emp_id"] = emp_id
    try:
        r = requests.post(API_URL, data=data, timeout=2.5)
        if r.status_code == 200 and SHOW_DEBUG:
            print(f"[API] posted attendance for {name}")
    except Exception as e:
        print("[API ERROR]", e)

# ===========================
# Embedding loader
# ===========================
def load_embeddings_from_mysql():
    global _db_embeddings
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
    _db_embeddings = db_map
    return db_map

# ===========================
# Recognize util
# ===========================
def recognize(face, threshold=DETECT_THRESHOLD):
    emb = face.normed_embedding
    best_name = "unknown"
    best_score = -1.0
    for name, db_emb in _db_embeddings.items():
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

# ===========================
# Frame update helper
# ===========================
def _update_latest_frame(frame):
    global _latest_frame_jpeg
    # encode frame to JPEG bytes
    ret, jpeg = cv2.imencode('.jpg', frame)
    if not ret:
        return
    with _lock:
        _latest_frame_jpeg = jpeg.tobytes()

def get_latest_frame_jpeg():
    with _lock:
        return _latest_frame_jpeg

# ===========================
# The main detection loop (runnable in a thread)
# ===========================
def run_attendance_loop(video_source=VIDEO_SOURCE, line_y=LINE_Y):
    global RUN_CAMERA, _face_app, _db_embeddings
    # init model and embeddings
    if _face_app is None:
        _face_app = FaceAnalysis(name="buffalo_sc",
                                 providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"])
        _face_app.prepare(ctx_id=0, det_size=(640, 640))
    _db_embeddings = load_embeddings_from_mysql()
    # optionally refresh embeddings in another thread (simple)
    def refresher():
        while RUN_CAMERA:
            time.sleep(20)
            try:
                new_db = load_embeddings_from_mysql()
                if set(new_db.keys()) != set(_db_embeddings.keys()):
                    if SHOW_DEBUG:
                        print("[REFRESH] embeddings updated:", list(new_db.keys()))
            except Exception as e:
                print("[REFRESH ERROR]", e)
    # start refresher thread
    threading.Thread(target=refresher, daemon=True).start()

    cap = cv2.VideoCapture(video_source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("ERROR: kamera tidak bisa dibuka")
        RUN_CAMERA = False
        return

    print("Camera loop started.")
    # init per-run state if needed
    _last_seen.clear(); _prev_cy.clear(); _status.clear()

    DETECT_EVERY_N = 3
    frame_count = 0
    last_faces = []
    # ensure daily_attendance has today's set
    while RUN_CAMERA:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        h, w = frame.shape[:2]
        # draw line
        cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 0), 2)

        frame_count += 1

        if frame_count % DETECT_EVERY_N == 0:
            faces = _face_app.get(frame)
            last_faces = faces
        else:
            faces = last_faces

        now = time.time()
        today = datetime.now().strftime("%Y-%m-%d")
        if today not in _daily_attendance:
            _daily_attendance[today] = set()

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cy = int((y1 + y2) / 2)
            # recognize
            name, score = recognize(face)
            # draw box + label
            label = f"{name} ({score:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            if SHOW_DEBUG:
                print(f"[DEBUG] {name} | score={score:.3f} | cy={cy}")

            if name == "unknown":
                continue

            if name not in _prev_cy:
                _prev_cy[name] = cy
            if name not in _status:
                _status[name] = "above"

            # LINE CROSSING detection (atas -> bawah)
            if _status[name] == "above" and _prev_cy[name] < line_y and cy > line_y:
                employee_id = find_employee_id_by_name(get_db_conn(), name)
                key = (employee_id, ROOM_NAME)
                if key not in _daily_attendance[today]:
                    if key not in _last_seen or now - _last_seen[key] > COOLDOWN:
                        _daily_attendance[today].add(key)
                        _last_seen[key] = now

                        timestamp = time.ctime(now)
                        print(f"[HADIR] {name} pada {timestamp}")

                        # SIMPAN KE MySQL SEGERA
                        session = get_db_conn()
                        employee_id = find_employee_id_by_name(session, name)

                        if not has_attendance_today(session, employee_id, ROOM_NAME):
                            save_attendance_mysql(
                                emp_name=name, 
                                score=score, 
                                source="line_crossing",
                                room=ROOM_NAME
                                )
                        else:
                            print(f"[SKIP] {name} sudah absen hari ini di ruangan {ROOM_NAME}")
                        # save_attendance_mysql(emp_name=name, score=score, source="line_crossing", room=ROOM_NAME)
                        # post_attendance_api(name=name, score=score, source="line_crossing")

                _status[name] = "below"

            if _status[name] == "below" and cy < line_y:
                _status[name] = "above"

            _prev_cy[name] = cy

        # update latest frame for streamer (frame already has overlays)
        _update_latest_frame(frame)

    # end loop
    cap.release()
    print("Camera loop stopped.")
    _face_app = None

def stop_detecton():
    global RUN_CAMERA, THREAD
    RUN_CAMERA = False
    if THREAD is not None:
        THREAD.join()
        THREAD = None

# ===========================
# MJPEG stream generator (for FastAPI)
# ===========================
def mjpeg_generator():
    boundary = "--frame"
    while RUN_CAMERA:
        frame = get_latest_frame_jpeg()
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    # when camera stopped, send nothing more
    return
