# scripts/create_database_to_db.py  (adaptasi dari create_database.txt)
import os, cv2, numpy as np
from numpy.linalg import norm
from insightface.app import FaceAnalysis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.app.models import Employee, Embedding
from backend.app.db import SQLALCHEMY_DATABASE_URL

# setup db connection (atau pakai crud functions)
engine = create_engine(SQLALCHEMY_DATABASE_URL)
Session = sessionmaker(bind=engine)
session = Session()

app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=0, det_size=(640,640))

root = "dataset"
for name in os.listdir(root):
    folder = os.path.join(root, name)
    if not os.path.isdir(folder):
        continue

    embeddings_list = []
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)
        if img is None:
            print("Gagal baca:", img_path); continue
        faces = app.get(img)
        if len(faces) == 0:
            print("Tidak ada wajah:", img_path); continue
        face = faces[0]
        emb = face.embedding / norm(face.embedding)
        embeddings_list.append(emb)

    if embeddings_list:
        mean_emb = np.mean(embeddings_list, axis=0)
        # cek atau buat employee
        emp = session.query(Employee).filter(Employee.emp_id==name).first()
        if not emp:
            emp = Employee(emp_id=name, name=name)
            session.add(emp); session.commit(); session.refresh(emp)
        # simpan embedding
        emb_bytes = mean_emb.tobytes()
        e = Embedding(employee_id=emp.id, model_name="buffalo_sc", embedding=emb_bytes)
        session.add(e); session.commit()
        print(f"✔ berhasil: {name}, {len(embeddings_list)} embedding(s) disimpan ke DB")
