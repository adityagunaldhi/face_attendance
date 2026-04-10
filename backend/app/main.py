# backend/app/main.py

import io
import json
import numpy as np
import threading
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi import BackgroundTasks
from sqlalchemy.orm import Session
from . import db, models, crud, schemas
from . import camera_service

# ======================================================
# 1. Inisialisasi APP FastAPI
# ======================================================
app = FastAPI()

# ======================================================
# 2. CORS SETUP (supaya fetch dari HTML tidak gagal)
# ======================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================
# 3. Templates Directory
# ======================================================
templates = Jinja2Templates(directory="app/templates")

# ======================================================
# 4. ROUTES UNTUK HTML/UI
# ======================================================
@app.get("/add_person", response_class=HTMLResponse)
def add_person_page(request: Request):
    return templates.TemplateResponse("add_person.html", {"request": request})


@app.get("/attendance_view", response_class=HTMLResponse)
def attendance_view_page(request: Request):
    return templates.TemplateResponse("attendance_view.html", {"request": request})


@app.get("/admin/camera_control", response_class=HTMLResponse)
def camera_control_page(request: Request):
    return templates.TemplateResponse("camera_control.html", {"request": request})


@app.post("/admin/start_detection")
def start_detection():
    if camera_service.RUN_CAMERA:
        return {"status": "already_running"}
    camera_service.RUN_CAMERA = True
    camera_service.THREAD = threading.Thread(target=camera_service.run_attendance_loop, daemon=True)
    camera_service.THREAD.start()
    return {"status": "started"}


@app.post("/admin/stop_detection")
def stop_detection():
    if not camera_service.RUN_CAMERA:
        return {"status": "not_running"}
    camera_service.RUN_CAMERA = False
    return {"status": "stopping"}

from fastapi.responses import StreamingResponse

@app.get("/admin/camera_stream")
def camera_stream():
    # StreamingResponse will iterate over the generator
    return StreamingResponse(camera_service.mjpeg_generator(),
                             media_type='multipart/x-mixed-replace; boundary=frame')

# ======================================================
# 5. Buat semua tabel database
# ======================================================
models.Base.metadata.create_all(bind=db.engine)

# ======================================================
# 6. API: ENROLLMENT
# ======================================================
@app.post("/api/enroll")
async def enroll(
    emp_id: str = Form(...),
    name: str = Form(...),
    images: list[UploadFile] = File(...)
):
    session: Session = db.SessionLocal()

    try:
        # cek apakah employee sudah ada
        employee = crud.get_employee_by_empid(session, emp_id)
        if not employee:
            employee = crud.create_employee(session, emp_id=emp_id, name=name)

        # Load InsightFace
        from insightface.app import FaceAnalysis
        app_af = FaceAnalysis(name="buffalo_sc")
        app_af.prepare(ctx_id=0, det_size=(640, 640))

        import cv2

        # proses semua foto
        for file in images:
            contents = await file.read()
            npimg = np.frombuffer(contents, dtype=np.uint8)
            img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

            faces = app_af.get(img)
            if not faces:
                continue

            face = faces[0]
            emb = face.embedding / np.linalg.norm(face.embedding)
            emb_bytes = emb.tobytes()

            # simpan embedding
            crud.create_embedding(
                session,
                employee.id,
                model_name="buffalo_sc",
                embedding_bytes=emb_bytes
            )

            # simpan foto (opsional)
            crud.create_photo(
                session,
                employee.id,
                filename=file.filename,
                image_bytes=contents
            )

        return JSONResponse({
            "status": "ok",
            "employee": {
                "id": employee.id,
                "emp_id": employee.emp_id,
                "name": employee.name
            }
        })

    finally:
        session.close()


# ======================================================
# 7. API: SAVE ATTENDANCE
# ======================================================
@app.post("/api/attendance")
async def attendance(
    emp_id: str = Form(None),
    name: str = Form(...),
    score: float = Form(None),
    source: str = Form("realtime")
):
    session: Session = db.SessionLocal()

    try:
        # cari employee berdasarkan emp_id
        emp = None
        if emp_id:
            emp = crud.get_employee_by_empid(session, emp_id)

        emp_db_id = emp.id if emp else None

        # simpan ke tabel attendance
        crud.create_attendance(
            session,
            employee_id=emp_db_id,
            emp_name=name,
            score=score,
            source=source
        )

        return {"status": "ok"}

    finally:
        session.close()

# ======================================================
# 8. API: GET ATTENDANCE RECORDS
# ======================================================
@app.get("/api/attendance_list")
def attendance_list(limit: int = 100):
    session: Session = db.SessionLocal()
    try:
        rows = crud.list_attendance(session)
        result = []
        for r in rows:
            result.append({
                "id": r.id,
                "employee_id": r.employee_id,
                "emp_name": r.emp_name,
                "score": r.score,
                "source": r.source,
                "room": r.room,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S")
            })
        return result
    finally:
        session.close()

# ======================================================
# 9. ROUTES: ADMIN - EMPLOYEES PAGE
# ======================================================
@app.get("/admin/employees", response_class=HTMLResponse)
def employees_page(request: Request):
    return templates.TemplateResponse("employees.html", {"request": request})

# ======================================================
# 10. API: LIST EMPLOYEES
# ======================================================
@app.get("/admin/api/employees")
def api_list_employees():
    session = db.SessionLocal()
    try:
        rows = crud.list_employees(session)
        result = []
        for e in rows:
            result.append({
                "id": e.id,
                "emp_id": e.emp_id,
                "name": e.name,
                "created_at": e.created_at.strftime("%Y-%m-%d %H:%M:%S")
            })
        return result
    finally:
        session.close()

# ======================================================
# 11. API: DELETE 
# ======================================================
@app.delete("/admin/api/employee/{id}")
def api_delete_employee(id: int):
    session = db.SessionLocal()
    try:
        # hapus embedding & foto karyawan
        crud.delete_embedding_by_employee(session, id)
        crud.delete_photos_by_employee(session, id)

        # hapus attendance milik karyawan (opsional)
        crud.delete_attendance_by_employee(session, id)

        # hapus employee
        ok = crud.delete_employee(session, id)
        if ok:
            return {"message": "Employee deleted."}
        return {"message": "Employee not found."}
    finally:
        session.close()

# ======================================================
# 12. ROUTES: ADMIN - EDIT EMPLOYEE PAGE
# ======================================================
@app.get("/admin/edit_employee/{id}", response_class=HTMLResponse)
def edit_employee_page(request: Request, id: int):
    return templates.TemplateResponse("edit_employee.html", {"request": request})

# ======================================================
# 13. API: GET EMPLOYEE BY ID
# ======================================================
@app.get("/admin/api/employee/{id}")
def api_get_employee(id: int):
    session = db.SessionLocal()
    try:
        emp = crud.get_employee_by_id(session, id)
        if not emp:
            return {"error": "Employee not found"}
        return {
            "id": emp.id,
            "emp_id": emp.emp_id,
            "name": emp.name,
            "created_at": emp.created_at.strftime("%Y-%m-%d %H:%M:%S")
        }
    finally:
        session.close()

# ======================================================
# 14. API: UPDATE EMPLOYEE
# ======================================================
@app.put("/admin/api/employee/{id}")
async def api_update_employee(id: int, data: dict):
    session = db.SessionLocal()
    try:
        new_name = data.get("name")
        updated = crud.update_employee(session, id, new_name)
        if updated:
            return {"message": "Employee updated successfully"}
        return {"message": "Employee not found"}
    finally:
        session.close()


# ======================================================
# 15. CRUD Function Update Employee (in crud.py)
# ======================================================
def update_employee(session: Session, id: int, name: str):
    emp = session.query(models.Employee).filter(models.Employee.id == id).first()
    if not emp:
        return None
    emp.name = name
    session.commit()
    session.refresh(emp)
    return emp

# ======================================================
# 16. ROUTES: ADMIN - DASHBOARD PAGE
# ======================================================
@app.get("/admin/dashboard", response_class=HTMLResponse)
def admin_dashboard(request: Request):
    return templates.TemplateResponse("admin_dashboard.html", {"request": request})

# ======================================================
# 17. ROUTES: ADMIN - EMPLOYEES PAGE
# ======================================================
@app.get("/admin/employees", response_class=HTMLResponse)
def employees_page(request: Request):
    return templates.TemplateResponse("employee.html", {"request": request})

# ======================================================
# 18. ROUTES: ADMIN - CAMERA CONTROL PAGE
# ======================================================
@app.get("/admin/camera_control", response_class=HTMLResponse)
def camera_control_page(request: Request):
    return templates.TemplateResponse("camera_control.html", {"request": request})
