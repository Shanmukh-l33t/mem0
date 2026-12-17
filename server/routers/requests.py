import uuid
from datetime import datetime

from auth import require_admin
from db import get_db
from fastapi import APIRouter, Depends, Query
from models import RequestLog
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

router = APIRouter(prefix="/requests", tags=["requests"])


class RequestLogItem(BaseModel):
    id: uuid.UUID
    method: str
    path: str
    status_code: int
    latency_ms: float
    auth_type: str
    created_at: datetime

    model_config = {"from_attributes": True}


API_KEY_AUTH_TYPES = ("api_key", "admin_api_key")


class RequestStats(BaseModel):
    total_requests: int
    successful_requests: int
    average_latency_ms: float


@router.get("/stats", response_model=RequestStats)
def get_request_stats(
    _auth=Depends(require_admin),
    db: Session = Depends(get_db),
):
    total, successful, average_latency = db.execute(
        select(
            func.count(RequestLog.id),
            func.sum(case((RequestLog.status_code < 400, 1), else_=0)),
            func.avg(RequestLog.latency_ms),
        ).where(RequestLog.auth_type.in_(API_KEY_AUTH_TYPES))
    ).one()
    return RequestStats(
        total_requests=total or 0,
        successful_requests=successful or 0,
        average_latency_ms=float(average_latency or 0),
    )


@router.get("", response_model=list[RequestLogItem])
def list_requests(
    _auth=Depends(require_admin),
    db: Session = Depends(get_db),
    limit: int = Query(default=50, ge=1, le=200),
):
    logs = (
        db.execute(
            select(RequestLog)
            .where(RequestLog.auth_type.in_(API_KEY_AUTH_TYPES))
            .order_by(RequestLog.created_at.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return logs
