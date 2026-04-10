from pydantic import BaseModel

class AttendanceCreate(BaseModel):
    name: str
    score: float | None = None
    source: str | None = "realtime"

class EmployeeCreate(BaseModel):
    emp_id: str
    name: str
