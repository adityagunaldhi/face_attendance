# scripts/realtime_attendance_post.py  (adaptasi dari employee_attendance.txt)
import time, csv, requests, json, cv2, numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

API_URL = "http://127.0.0.1:8000/api/attendance"

# load model & db embeddings (sama seperti file asli)
app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=0, det_size=(1024, 1024))
db = np.load("db_employee.npy", allow_pickle=True).item()  # jika masih memakai .npy
# OR: kamu bisa load embeddings dari DB dan buat dict name->vector

def post_attendance(name, score):
    try:
        data = {"name": name, "score": float(score)}
        r = requests.post(API_URL, data=data, timeout=2)
        return r.status_code == 200
    except Exception as e:
        print("POST error:", e)
        return False

# pada loop ketika mengappend ATTENDANCES tambahkan:
# setelah ATTENDANCES.append((name, timestamp))
# panggil post_attendance(name, score)
