from datetime import datetime
from unittest import result
from sqlalchemy.orm import Session
from sqlalchemy import func
from . import models


# ============================
# EMPLOYEE CRUD
# ============================

def get_employee_by_empid(session: Session, emp_id: str):
    return session.query(models.Employee).filter(models.Employee.emp_id == emp_id).first()


def get_employee_by_id(session: Session, id: int):
    return session.query(models.Employee).filter(models.Employee.id == id).first()


def list_employees(session: Session):
    return session.query(models.Employee).order_by(models.Employee.created_at.desc()).all()


def create_employee(session: Session, emp_id: str, name: str):
    emp = models.Employee(emp_id=emp_id, name=name)
    session.add(emp)
    session.commit()
    session.refresh(emp)
    return emp


def update_employee(session: Session, id: int, name: str):
    emp = get_employee_by_id(session, id)
    if not emp:
        return None
    emp.name = name
    session.commit()
    session.refresh(emp)
    return emp


def delete_employee(session: Session, id: int):
    emp = get_employee_by_id(session, id)
    if not emp:
        return False
    session.delete(emp)
    session.commit()
    return True


# ============================
# EMBEDDINGS CRUD
# ============================

def create_embedding(session: Session, employee_id: int, model_name: str, embedding_bytes: bytes):
    emb = models.Embedding(
        employee_id=employee_id,
        model_name=model_name,
        embedding=embedding_bytes
    )
    session.add(emb)
    session.commit()
    session.refresh(emb)
    return emb


def delete_embedding_by_employee(session: Session, employee_id: int):
    session.query(models.Embedding).filter(models.Embedding.employee_id == employee_id).delete()
    session.commit()


# ============================
# PHOTO CRUD
# ============================

def create_photo(session: Session, employee_id: int, filename: str, image_bytes: bytes):
    p = models.Photo(
        employee_id=employee_id,
        filename=filename,
        image=image_bytes
    )
    session.add(p)
    session.commit()
    session.refresh(p)
    return p


def delete_photos_by_employee(session: Session, employee_id: int):
    session.query(models.Photo).filter(models.Photo.employee_id == employee_id).delete()
    session.commit()


# ============================
# ATTENDANCE CRUD
# ============================

def create_attendance(session: Session, employee_id: int, emp_name: str, score, source: str):
    att = models.Attendance(
        employee_id=employee_id,
        emp_name=emp_name,
        score=score,
        source=source
    )
    session.add(att)
    session.commit()
    session.refresh(att)
    return att


def list_attendance(session: Session):
    return session.query(models.Attendance).order_by(models.Attendance.created_at.desc()).all()


# ---------- SEARCH BY DATE ----------
def list_attendance_by_date(session: Session, date: str):
    """
    date format: YYYY-MM-DD
    """
    return session.query(models.Attendance)\
        .filter(func.date(models.Attendance.created_at) == date)\
        .order_by(models.Attendance.created_at.desc())\
        .all()


# ---------- SEARCH BY EMPLOYEE ----------
def list_attendance_by_employee(session: Session, emp_name: str):
    return session.query(models.Attendance)\
        .filter(models.Attendance.emp_name == emp_name)\
        .order_by(models.Attendance.created_at.desc())\
        .all()


# ---------- DELETE ALL ATTENDANCE OF EMPLOYEE ----------
def delete_attendance_by_employee(session: Session, emp_name: str):
    session.query(models.Attendance).filter(models.Attendance.emp_name == emp_name).delete()
    session.commit()

def has_attendance_today(conn, employee_id, room):
    today = datetime.now().strftime("%Y-%m-%d")
    sql = """
    SELECT id FROM attendance
    WHERE employee_id = %s AND room = %s AND DATE(created_at) = %s
    LIMIT 1
    """
    try:

        with conn.cursor() as cursor:
            cursor.execute(sql, (employee_id, room, today))
            r = cursor.fetchone()
            return r is not None
    except Exception as e:
        print(f"Error checking attendance: {e}")
        return False
   