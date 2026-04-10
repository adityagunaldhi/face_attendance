from sqlalchemy import Column, Integer, String, LargeBinary, Float, ForeignKey, TIMESTAMP, func
from sqlalchemy.orm import relationship
from .db import Base

class Employee(Base):
    __tablename__ = "employees"
    id = Column(Integer, primary_key=True, index=True)
    emp_id = Column(String(64), unique=True, index=True)
    name = Column(String(255))
    created_at = Column(TIMESTAMP, server_default=func.now())

class Embedding(Base):
    __tablename__ = "embeddings"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id"))
    model_name = Column(String(128))
    embedding = Column(LargeBinary)  # simpan numpy bytes
    created_at = Column(TIMESTAMP, server_default=func.now())

class Photo(Base):
    __tablename__ = "photos"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id"))
    filename = Column(String(255))
    image = Column(LargeBinary)

class Attendance(Base):
    __tablename__ = "attendance"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id"), nullable=True)
    emp_name = Column(String(255))
    score = Column(Float)
    source = Column(String(64))
    room = Column(String(50), nullable=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
