import base64
import csv
from datetime import datetime, timezone
import hashlib
import hmac
import io
import os
import secrets
import threading
import time
from typing import List, Optional

import anyio
import cv2
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    func,
    inspect,
    text,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from cv_pipeline.feature_extractor import VisionPipeline
from ml_engine.predictor import AttentionPredictor


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SQLITE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'learnsense.db')}"
DATABASE_URL = os.environ.get("DATABASE_URL", DEFAULT_SQLITE_URL).strip() or DEFAULT_SQLITE_URL

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=10,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

KEY_LEASE_SECONDS = max(30, int(os.environ.get("KEY_LEASE_SECONDS", "120")))
MAX_CROWD_FACES = max(5, int(os.environ.get("MAX_CROWD_FACES", "60")))
CROWD_DETECTION_CONF = float(os.environ.get("CROWD_DETECTION_CONF", "0.25"))
CROWD_PRESENCE_CONF = float(os.environ.get("CROWD_PRESENCE_CONF", "0.25"))


class WorkspaceCredential(Base):
    __tablename__ = "workspace_credentials"

    key_hash = Column(String(64), primary_key=True, index=True)
    username = Column(String(80), nullable=False)
    password_hash = Column(String(256), nullable=False)
    active_holder_token = Column(String(128), nullable=True)
    last_seen_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class StudySession(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)
    key_hash = Column(String(64), nullable=False, index=True, default="")
    subject_name = Column(String(120), nullable=False, default="Period 1")
    started_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    ended_at = Column(DateTime(timezone=True), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)

    logs = relationship("MetricLog", back_populates="session", cascade="all, delete-orphan")


class MetricLog(Base):
    __tablename__ = "metric_logs"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False, index=True)
    recorded_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    total_faces = Column(Integer, nullable=False, default=0)
    attentive_count = Column(Integer, nullable=False, default=0)
    distracted_count = Column(Integer, nullable=False, default=0)
    sleeping_count = Column(Integer, nullable=False, default=0)
    avg_attention_score = Column(Float, nullable=False, default=0.0)

    session = relationship("StudySession", back_populates="logs")


Base.metadata.create_all(bind=engine)


def ensure_schema():
    inspector = inspect(engine)
    if "sessions" in inspector.get_table_names():
        cols = {col["name"] for col in inspector.get_columns("sessions")}
        if "key_hash" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE sessions ADD COLUMN key_hash VARCHAR(64) NOT NULL DEFAULT ''"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_sessions_key_hash ON sessions (key_hash)"))


ensure_schema()


# --- Pydantic Schemas ---

class KeyAuthRequest(BaseModel):
    access_key: str = Field(..., min_length=4, max_length=200)
    username: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=4, max_length=128)
    holder_token: Optional[str] = Field(default=None, max_length=128)


class KeyAuthResponse(BaseModel):
    authenticated: bool
    holder_token: str
    username: str
    message: str


class SessionStartRequest(BaseModel):
    subject_name: str = Field(default="Period 1", min_length=1, max_length=120)


class SessionUpdateRequest(BaseModel):
    subject_name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    is_active: Optional[bool] = None


class SessionResponse(BaseModel):
    session_id: int
    subject_name: str
    started_at: datetime
    ended_at: Optional[datetime] = None
    is_active: bool


class MetricLogCreate(BaseModel):
    session_id: int = Field(..., ge=1)
    total_faces: int = Field(..., ge=0)
    attentive_count: int = Field(..., ge=0)
    distracted_count: int = Field(..., ge=0)
    sleeping_count: int = Field(..., ge=0)
    avg_attention_score: float = Field(..., ge=0.0, le=100.0)


class FramePayload(BaseModel):
    session_id: int = Field(..., ge=1)
    image_base64: str


class MetricLogResponse(BaseModel):
    id: int
    session_id: int
    recorded_at: datetime
    total_faces: int
    attentive_count: int
    distracted_count: int
    sleeping_count: int
    avg_attention_score: float

    class Config:
        from_attributes = True


class SessionSummaryResponse(BaseModel):
    session_id: int
    subject_name: str
    is_active: bool
    started_at: datetime
    ended_at: Optional[datetime] = None
    total_samples: int
    avg_attention_score: float
    total_attentive_events: int
    total_distracted_events: int
    total_sleeping_events: int
    recent_logs: List[MetricLogResponse]


class WorkspaceStatsResponse(BaseModel):
    total_sessions: int
    active_sessions: int
    total_samples: int
    overall_avg_score: float
    total_attentive_events: int
    total_distracted_events: int
    total_sleeping_events: int


class PeriodComparisonItem(BaseModel):
    session_id: int
    subject_name: str
    is_active: bool
    started_at: datetime
    ended_at: Optional[datetime] = None
    total_samples: int
    avg_attention_score: float
    total_attentive: int
    total_distracted: int
    total_sleeping: int


# --- FastAPI App ---

app = FastAPI(title="LearnSense API", version="1.7.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def hash_access_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def hash_password(raw_password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", raw_password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(raw_password: str, stored_hash: str) -> bool:
    try:
        salt, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    actual_hex = hashlib.pbkdf2_hmac(
        "sha256", raw_password.encode("utf-8"), salt.encode("utf-8"), 120_000
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


def _is_lease_expired(last_seen: Optional[datetime], now: datetime) -> bool:
    if last_seen is None:
        return True
    aware_seen = last_seen if last_seen.tzinfo is not None else last_seen.replace(tzinfo=timezone.utc)
    return (now - aware_seen).total_seconds() > KEY_LEASE_SECONDS


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_workspace_key(
    db: Session = Depends(get_db),
    x_train_key: Optional[str] = Header(default=None, alias="X-Train-Key"),
    x_holder_token: Optional[str] = Header(default=None, alias="X-Holder-Token"),
) -> str:
    cleaned = (x_train_key or "").strip()
    if not cleaned or len(cleaned) < 4 or len(cleaned) > 200:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-Train-Key header (must be 4-200 characters)",
        )

    key_hash = hash_access_key(cleaned)
    now = datetime.now(timezone.utc)
    cred = db.query(WorkspaceCredential).filter(WorkspaceCredential.key_hash == key_hash).first()

    if cred is None:
        raise HTTPException(
            status_code=401,
            detail="This access key is not registered yet. Sign in with a username and password first.",
        )

    if not cred.password_hash:
        raise HTTPException(
            status_code=401,
            detail="Classroom password not configured for this access key. Sign in on the login page first.",
        )

    if cred.active_holder_token and not _is_lease_expired(cred.last_seen_at, now):
        provided_token = (x_holder_token or "").strip()
        if not provided_token or not hmac.compare_digest(provided_token, cred.active_holder_token):
            raise HTTPException(
                status_code=409,
                detail="This classroom access key is already active on another device. Please change your access key.",
            )

    if x_holder_token and x_holder_token.strip():
        cred.active_holder_token = x_holder_token.strip()
        cred.last_seen_at = now
        db.commit()

    return key_hash


_init_lock = threading.Lock()
_max_concurrent_frames = max(1, int(os.environ.get("MAX_CONCURRENT_FRAMES", "2")))
_frame_semaphore = threading.BoundedSemaphore(value=_max_concurrent_frames)
_vision_pipeline: Optional[VisionPipeline] = None
_attention_predictor: Optional[AttentionPredictor] = None


def get_vision_pipeline() -> VisionPipeline:
    global _vision_pipeline
    if _vision_pipeline is None:
        with _init_lock:
            if _vision_pipeline is None:
                _vision_pipeline = VisionPipeline(
                    max_num_faces=MAX_CROWD_FACES,
                    min_detection_conf=CROWD_DETECTION_CONF,
                    min_presence_conf=CROWD_PRESENCE_CONF,
                )
    return _vision_pipeline


def get_attention_predictor() -> AttentionPredictor:
    global _attention_predictor
    if _attention_predictor is None:
        with _init_lock:
            if _attention_predictor is None:
                _attention_predictor = AttentionPredictor("attention_model.joblib")
    return _attention_predictor


def _decode_base64_image(image_base64: str) -> np.ndarray:
    b64_str = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
    img_bytes = base64.b64decode(b64_str)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image frame")
    return frame


def _run_frame_inference_sync(image_base64: str) -> dict:
    acquired = _frame_semaphore.acquire(timeout=8.0)
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail="Server is busy processing other camera frames; retry shortly.",
        )
    try:
        frame = _decode_base64_image(image_base64)
        pipeline = get_vision_pipeline()
        predictor = get_attention_predictor()

        _, faces = pipeline.extract_features(frame, timestamp=time.time())
        for face in faces:
            code, label = predictor.predict(face)
            face["state_code"] = code
            face["state_label"] = label

        return pipeline.summarize_frame(faces)
    finally:
        _frame_semaphore.release()


def _get_owned_session(db: Session, session_id: int, key_hash: str) -> StudySession:
    study_session = (
        db.query(StudySession)
        .filter(StudySession.id == session_id, StudySession.key_hash == key_hash)
        .first()
    )
    if not study_session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found for this classroom access key")
    return study_session


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "LearnSense API"}


@app.post("/api/auth/login", response_model=KeyAuthResponse)
def authenticate_workspace(payload: KeyAuthRequest, db: Session = Depends(get_db)):
    raw_key = payload.access_key.strip()
    username = payload.username.strip()
    password = payload.password

    key_hash = hash_access_key(raw_key)
    now = datetime.now(timezone.utc)
    cred = db.query(WorkspaceCredential).filter(WorkspaceCredential.key_hash == key_hash).first()

    if cred is None:
        token = secrets.token_urlsafe(24)
        cred = WorkspaceCredential(
            key_hash=key_hash,
            username=username,
            password_hash=hash_password(password),
            active_holder_token=token,
            last_seen_at=now,
            updated_at=now,
        )
        db.add(cred)
        db.commit()
        return KeyAuthResponse(
            authenticated=True,
            holder_token=token,
            username=username,
            message="Classroom credentials registered and unique access key claimed.",
        )

    if not cred.password_hash:
        cred.username = username
        cred.password_hash = hash_password(password)
        token = secrets.token_urlsafe(24)
        cred.active_holder_token = token
        cred.last_seen_at = now
        cred.updated_at = now
        db.commit()
        return KeyAuthResponse(
            authenticated=True,
            holder_token=token,
            username=username,
            message="Classroom username and password set for this access key.",
        )

    if cred.username.lower() != username.lower() or not verify_password(password, cred.password_hash):
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password for this classroom access key.",
        )

    existing_token = (payload.holder_token or "").strip()
    if (
        cred.active_holder_token
        and not _is_lease_expired(cred.last_seen_at, now)
        and (not existing_token or not hmac.compare_digest(existing_token, cred.active_holder_token))
    ):
        raise HTTPException(
            status_code=409,
            detail="Another user is currently active with this access key. Change your access key or wait for them to release it.",
        )

    token = (
        existing_token
        if existing_token and cred.active_holder_token and hmac.compare_digest(existing_token, cred.active_holder_token)
        else secrets.token_urlsafe(24)
    )
    cred.active_holder_token = token
    cred.last_seen_at = now
    cred.updated_at = now
    db.commit()

    return KeyAuthResponse(
        authenticated=True,
        holder_token=token,
        username=cred.username,
        message="Authenticated for classroom workspace.",
    )


@app.post("/api/auth/logout")
def release_workspace_key(
    db: Session = Depends(get_db),
    x_train_key: Optional[str] = Header(default=None, alias="X-Train-Key"),
    x_holder_token: Optional[str] = Header(default=None, alias="X-Holder-Token"),
):
    cleaned = (x_train_key or "").strip()
    token = (x_holder_token or "").strip()
    if not cleaned:
        return {"released": False}
    key_hash = hash_access_key(cleaned)
    cred = db.query(WorkspaceCredential).filter(WorkspaceCredential.key_hash == key_hash).first()
    if cred and cred.active_holder_token and token and hmac.compare_digest(token, cred.active_holder_token):
        cred.active_holder_token = None
        cred.updated_at = datetime.now(timezone.utc)
        db.commit()
        return {"released": True}
    return {"released": False}


@app.get("/api/workspace/stats", response_model=WorkspaceStatsResponse)
def get_workspace_stats(
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    total_sessions = db.query(func.count(StudySession.id)).filter(StudySession.key_hash == key_hash).scalar() or 0
    active_sessions = (
        db.query(func.count(StudySession.id))
        .filter(StudySession.key_hash == key_hash, StudySession.is_active.is_(True))
        .scalar()
        or 0
    )

    agg = (
        db.query(
            func.count(MetricLog.id).label("total_samples"),
            func.coalesce(func.avg(MetricLog.avg_attention_score), 0.0).label("avg_score"),
            func.coalesce(func.sum(MetricLog.attentive_count), 0).label("att_sum"),
            func.coalesce(func.sum(MetricLog.distracted_count), 0).label("dis_sum"),
            func.coalesce(func.sum(MetricLog.sleeping_count), 0).label("slp_sum"),
        )
        .join(StudySession, MetricLog.session_id == StudySession.id)
        .filter(StudySession.key_hash == key_hash)
        .one()
    )

    return WorkspaceStatsResponse(
        total_sessions=int(total_sessions),
        active_sessions=int(active_sessions),
        total_samples=int(agg.total_samples or 0),
        overall_avg_score=round(float(agg.avg_score or 0.0), 2),
        total_attentive_events=int(agg.att_sum or 0),
        total_distracted_events=int(agg.dis_sum or 0),
        total_sleeping_events=int(agg.slp_sum or 0),
    )


@app.get("/api/workspace/periods", response_model=List[PeriodComparisonItem])
def get_period_comparison(
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    sessions = (
        db.query(StudySession)
        .filter(StudySession.key_hash == key_hash)
        .order_by(StudySession.id.asc())
        .all()
    )

    items: List[PeriodComparisonItem] = []
    for s in sessions:
        agg = (
            db.query(
                func.count(MetricLog.id).label("total_samples"),
                func.coalesce(func.avg(MetricLog.avg_attention_score), 0.0).label("avg_score"),
                func.coalesce(func.sum(MetricLog.attentive_count), 0).label("att_sum"),
                func.coalesce(func.sum(MetricLog.distracted_count), 0).label("dis_sum"),
                func.coalesce(func.sum(MetricLog.sleeping_count), 0).label("slp_sum"),
            )
            .filter(MetricLog.session_id == s.id)
            .one()
        )
        items.append(
            PeriodComparisonItem(
                session_id=s.id,
                subject_name=s.subject_name,
                is_active=s.is_active,
                started_at=s.started_at,
                ended_at=s.ended_at,
                total_samples=int(agg.total_samples or 0),
                avg_attention_score=round(float(agg.avg_score or 0.0), 2),
                total_attentive=int(agg.att_sum or 0),
                total_distracted=int(agg.dis_sum or 0),
                total_sleeping=int(agg.slp_sum or 0),
            )
        )
    return items


@app.get("/api/sessions", response_model=List[SessionResponse])
def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    sessions = (
        db.query(StudySession)
        .filter(StudySession.key_hash == key_hash)
        .order_by(StudySession.id.desc())
        .limit(limit)
        .all()
    )
    sessions.reverse()
    return [
        SessionResponse(
            session_id=s.id,
            subject_name=s.subject_name,
            started_at=s.started_at,
            ended_at=s.ended_at,
            is_active=s.is_active,
        )
        for s in sessions
    ]


@app.post("/api/sessions/start", response_model=SessionResponse)
def start_session(
    payload: SessionStartRequest,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    existing_count = db.query(func.count(StudySession.id)).filter(StudySession.key_hash == key_hash).scalar() or 0
    default_period_name = f"Period {int(existing_count) + 1}"
    cleaned_name = payload.subject_name.strip() or default_period_name

    new_session = StudySession(
        key_hash=key_hash,
        subject_name=cleaned_name,
        started_at=datetime.now(timezone.utc),
        is_active=True,
    )
    db.add(new_session)
    db.commit()
    db.refresh(new_session)
    return SessionResponse(
        session_id=new_session.id,
        subject_name=new_session.subject_name,
        started_at=new_session.started_at,
        ended_at=new_session.ended_at,
        is_active=new_session.is_active,
    )


@app.patch("/api/sessions/{session_id}", response_model=SessionResponse)
def update_session(
    session_id: int,
    payload: SessionUpdateRequest,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    study_session = _get_owned_session(db, session_id, key_hash)
    if payload.subject_name is not None:
        cleaned_name = payload.subject_name.strip()
        if cleaned_name:
            study_session.subject_name = cleaned_name
    if payload.is_active is not None:
        study_session.is_active = payload.is_active
        if payload.is_active:
            study_session.ended_at = None
        elif study_session.ended_at is None:
            study_session.ended_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(study_session)
    return SessionResponse(
        session_id=study_session.id,
        subject_name=study_session.subject_name,
        started_at=study_session.started_at,
        ended_at=study_session.ended_at,
        is_active=study_session.is_active,
    )


@app.post("/api/sessions/{session_id}/end", response_model=SessionResponse)
def end_session(
    session_id: int,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    study_session = _get_owned_session(db, session_id, key_hash)
    study_session.is_active = False
    study_session.ended_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(study_session)
    return SessionResponse(
        session_id=study_session.id,
        subject_name=study_session.subject_name,
        started_at=study_session.started_at,
        ended_at=study_session.ended_at,
        is_active=study_session.is_active,
    )


@app.delete("/api/sessions/{session_id}")
def delete_session(
    session_id: int,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    study_session = _get_owned_session(db, session_id, key_hash)
    db.delete(study_session)
    db.commit()
    return {"deleted": True, "session_id": session_id}


@app.get("/api/sessions/{session_id}/export.csv")
def export_session_csv(
    session_id: int,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    study_session = _get_owned_session(db, session_id, key_hash)
    logs = (
        db.query(MetricLog)
        .filter(MetricLog.session_id == session_id)
        .order_by(MetricLog.id.asc())
        .all()
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "log_id",
        "session_id",
        "subject_name",
        "recorded_at",
        "total_faces",
        "attentive_count",
        "distracted_count",
        "sleeping_count",
        "avg_attention_score",
    ])
    for row in logs:
        writer.writerow([
            row.id,
            row.session_id,
            study_session.subject_name,
            row.recorded_at.isoformat() if row.recorded_at else "",
            row.total_faces,
            row.attentive_count,
            row.distracted_count,
            row.sleeping_count,
            row.avg_attention_score,
        ])

    buffer.seek(0)
    filename = f"learnsense_session_{session_id}.csv"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/metrics/log", response_model=MetricLogResponse)
def log_metrics(
    payload: MetricLogCreate,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    _get_owned_session(db, payload.session_id, key_hash)
    entry = MetricLog(
        session_id=payload.session_id,
        recorded_at=datetime.now(timezone.utc),
        total_faces=payload.total_faces,
        attentive_count=payload.attentive_count,
        distracted_count=payload.distracted_count,
        sleeping_count=payload.sleeping_count,
        avg_attention_score=round(payload.avg_attention_score, 2),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


@app.post("/api/metrics/frame", response_model=MetricLogResponse)
async def log_metrics_from_frame(
    payload: FramePayload = Body(...),
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    _get_owned_session(db, payload.session_id, key_hash)
    summary = await anyio.to_thread.run_sync(_run_frame_inference_sync, payload.image_base64)

    metric_row = MetricLog(
        session_id=payload.session_id,
        total_faces=summary["total_faces"],
        attentive_count=summary["attentive_count"],
        distracted_count=summary["distracted_count"],
        sleeping_count=summary["sleeping_count"],
        avg_attention_score=round(float(summary["avg_attention_score"]), 2),
    )
    db.add(metric_row)
    db.commit()
    db.refresh(metric_row)
    return metric_row


@app.get("/api/metrics/latest", response_model=List[MetricLogResponse])
def get_latest_metrics(
    limit: int = Query(default=100, ge=1, le=200),
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(MetricLog)
        .join(StudySession, MetricLog.session_id == StudySession.id)
        .filter(StudySession.key_hash == key_hash)
        .order_by(MetricLog.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return rows


@app.get("/api/sessions/{session_id}/summary", response_model=SessionSummaryResponse)
def get_session_summary(
    session_id: int,
    key_hash: str = Depends(require_workspace_key),
    db: Session = Depends(get_db),
):
    study_session = _get_owned_session(db, session_id, key_hash)
    agg = (
        db.query(
            func.count(MetricLog.id).label("total_samples"),
            func.coalesce(func.avg(MetricLog.avg_attention_score), 0.0).label("avg_score"),
            func.coalesce(func.sum(MetricLog.attentive_count), 0).label("att_sum"),
            func.coalesce(func.sum(MetricLog.distracted_count), 0).label("dis_sum"),
            func.coalesce(func.sum(MetricLog.sleeping_count), 0).label("slp_sum"),
        )
        .filter(MetricLog.session_id == session_id)
        .one()
    )

    recent = (
        db.query(MetricLog)
        .filter(MetricLog.session_id == session_id)
        .order_by(MetricLog.id.desc())
        .limit(30)
        .all()
    )
    recent.reverse()

    return SessionSummaryResponse(
        session_id=study_session.id,
        subject_name=study_session.subject_name,
        is_active=study_session.is_active,
        started_at=study_session.started_at,
        ended_at=study_session.ended_at,
        total_samples=int(agg.total_samples or 0),
        avg_attention_score=round(float(agg.avg_score or 0.0), 2),
        total_attentive_events=int(agg.att_sum or 0),
        total_distracted_events=int(agg.dis_sum or 0),
        total_sleeping_events=int(agg.slp_sum or 0),
        recent_logs=recent,
    )