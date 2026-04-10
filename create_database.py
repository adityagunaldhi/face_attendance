import os
import cv2
import numpy as np
from numpy.linalg import norm
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=0, det_size=(640,640))

root = "dataset"
database = {}

for name in os.listdir(root):
    folder = os.path.join(root, name)
    if not os.path.isdir(folder):
        continue

    embeds = []

    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)
        if img is None:
            print("Gagal baca:", img_path)
            continue

        faces = app.get(img)
        if len(faces) == 0:
            print("Tidak ada wajah:", img_path)
            continue

        face = faces[0]
        emb = face.embedding / norm(face.embedding)
        embeds.append(emb)

    if embeds:
        database[name] = np.mean(embeds, axis=0)
        print(f"✔ berhasil: {name}, {len(embeds)} embedding")

np.save("db_mahasiswa.npy", database)
print("\nDatabase selesai dibuat!")
print("Nama-nama terekam:", list(database.keys()))
