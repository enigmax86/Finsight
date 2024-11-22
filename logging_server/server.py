from fastapi import FastAPI, HTTPException
from logger_config import LoggingConfig, LogEntry
from datetime import datetime, timedelta
from typing import List, Optional
import uvicorn

app = FastAPI(title="Pathway Logging Server")
logging_config = LoggingConfig()

@app.on_event("startup")
async def startup_event():
    await logging_config.setup_indexes()

@app.post("/log", response_model=dict)
async def create_log(log_entry: LogEntry):
    """Create a new log entry"""
    await logging_config.log_entry(log_entry)
    return {"status": "success", "message": "Log entry created"}

@app.get("/logs", response_model=List[dict])
async def get_logs(
    session_id: Optional[str] = None,
    question_group_id: Optional[str] = None,
    component: Optional[str] = None,
    level: Optional[str] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    limit: int = 100
):
    """Retrieve logs with optional filters"""
    logs = await logging_config.get_logs(
        session_id=session_id,
        question_group_id=question_group_id,
        component=component,
        level=level,
        start_time=start_time,
        end_time=end_time,
        limit=limit
    )
    return logs

@app.delete("/cleanup")
async def cleanup_logs(days_to_keep: int = 30):
    """Clean up old logs"""
    await logging_config.cleanup_old_logs(days_to_keep)
    return {"status": "success", "message": f"Cleaned up logs older than {days_to_keep} days"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
