"""
Vedra AI V6.2 - Secure FastAPI Service (v6_2_fapi_secure.py)
Features:
  - AES-256 (Fernet) Encryption of all database files and saved face samples.
  - Double-write transaction safety with database backup recovery.
  - Dynamic on-the-fly decryption of face samples for gallery and download endpoints.
  - Optional Production API Key Security (X-API-Key header).
  - Async ThreadPoolExecutor for CPU-bound AI tasks and asyncio database lock.
  - Auto-scaling support: reads VEDRA_WORKER_PORT for port assignment by load balancer.
"""

import asyncio
import base64
import csv
import io
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Security, Depends
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# ─── Logging ──────────────────────────────────────────────────────────────────
_worker_port = os.environ.get("VEDRA_WORKER_PORT", "8000")
logging.basicConfig(
    level=logging.INFO,
    format=f"%(asctime)s [W:{_worker_port}] %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("VedraAPIV6.2")

# ─── Import secure engine ─────────────────────────────────────────────────────
try:
    from v6_2_vector_secure import AttendanceV6Secure
    from v6_1_vector import (
        BLUR_THRESHOLD, FACE_SAMPLES_DIR,
        MIN_LANDMARK_CONF_FOR_ATTENDANCE, MIN_LANDMARK_CONF_FOR_REGISTER,
        ROI_EXPAND, CSVManager, calculate_blur_score, calculate_frame_quality,
        draw_landmarks_on_frame, expand_to_square, haversine_distance, is_face_clear,
    )
    logger.info("✅ AI engine components imported successfully")
except ImportError as e:
    logger.error(f"❌ Import error: {e}")
    raise

_executor      = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
_db_lock       = asyncio.Lock()
_register_lock = asyncio.Lock()
system: Optional[AttendanceV6Secure] = None

# ─── API Key ──────────────────────────────────────────────────────────────────
API_KEY_NAME   = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
API_KEY: Optional[str] = None


def load_api_key():
    global API_KEY
    env_key = os.environ.get("VEDRA_API_KEY")
    if env_key:
        API_KEY = env_key.strip()
        logger.info("🔒 API Key enabled via VEDRA_API_KEY env var")
        return
    if os.path.exists("api_key.txt"):
        try:
            with open("api_key.txt", "r", encoding="utf-8") as f:
                API_KEY = f.read().strip() or None
            if API_KEY:
                logger.info("🔒 API Key enabled via api_key.txt")
                return
        except Exception as e:
            logger.error(f"api_key.txt read error: {e}")
    logger.warning("⚠️  No API Key set — running UNSECURED (dev mode)")


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)):
    if API_KEY is not None and api_key != API_KEY:
        raise HTTPException(401, "Invalid or missing API Key (header X-API-Key required)")


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global system
    logger.info(f"🚀 Vedra AI V6.2 starting on worker port {_worker_port} …")
    load_api_key()
    try:
        system = AttendanceV6Secure()
        total  = sum(system.face_sample_manager.get_sample_count(n) for n in system.db)
        logger.info(f"✅ Engine ready — users={len(system.db)}, samples={total}, models_ready={system.models_ready}")
    except Exception as e:
        logger.critical(f"❌ Engine initialization failed: {e}")
        system = None
    yield
    logger.info("🛑 Shutting down …")


app = FastAPI(
    title="Vedra AI V6.2 - Secure Face Recognition API",
    version="6.2.0-Secure",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


async def _run(fn, *args):
    return await asyncio.get_event_loop().run_in_executor(_executor, fn, *args)


# ─── Pydantic models ──────────────────────────────────────────────────────────
class ImageData(BaseModel):
    image_b64: str

class RegisterUserRequest(BaseModel):
    name:       str         = Field(..., min_length=1)
    location:   str         = Field("")
    face_id:    str         = Field("")
    role:       str         = Field("")
    country:    str         = Field("India")
    mobile:     str         = Field("")
    email:      str         = Field("")
    registered_lat:      Optional[float] = None
    registered_lng:      Optional[float] = None
    encrypt_embeddings:  Optional[bool]  = False
    samples_b64: List[str] = Field(..., min_length=3, max_length=10)

class MarkAttendanceRequest(BaseModel):
    name:           str             = Field(..., min_length=1)
    attendance_lat: Optional[float] = None
    attendance_lng: Optional[float] = None

class RecognizeAttendanceRequest(BaseModel):
    image_b64:      str
    attendance_lat: Optional[float] = None
    attendance_lng: Optional[float] = None

class UpdateUserRequest(BaseModel):
    name:     str           = Field(..., min_length=1)
    location: Optional[str] = None
    face_id:  Optional[str] = None
    role:     Optional[str] = None
    country:  Optional[str] = None
    mobile:   Optional[str] = None
    email:    Optional[str] = None

class RecognitionResult(BaseModel):
    name:              str
    match_found:       bool
    confidence:        float
    attendance_status: Optional[str]   = None
    in_time:           Optional[str]   = None
    out_time:          Optional[str]   = None
    hours_worked:      Optional[float] = None
    distance_m:        Optional[float] = None
    geo_ok:            bool            = True
    details:           Dict[str, Any]  = Field(default_factory=dict)


# ─── Image helpers ────────────────────────────────────────────────────────────
def _b64_to_cv2(b64: str) -> Optional[np.ndarray]:
    try:
        if "," in b64:
            b64 = b64.split(",")[1]
        arr = np.frombuffer(base64.b64decode(b64), np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        logger.error(f"base64→cv2 error: {e}")
        return None

def _cv2_to_b64(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf).decode("utf-8")

def sanitize_for_json(obj):
    if isinstance(obj, dict):   return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [sanitize_for_json(x) for x in obj]
    if isinstance(obj, tuple):  return tuple(sanitize_for_json(x) for x in obj)
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return sanitize_for_json(obj.tolist())
    return obj


# ─── Blocking AI helpers ──────────────────────────────────────────────────────
def _process_frame_recognize(frame, att_lat, att_lng):
    frame_q = calculate_frame_quality(frame)
    dets    = system.detect_faces(frame)
    if not dets:
        return None, None
    dets.sort(key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)
    bbox = dets[0]["bbox"]
    aligned, conf, landmarks = system.align_from_landmarks(frame, bbox, MIN_LANDMARK_CONF_FOR_ATTENDANCE)
    if aligned is None:
        return {"reason": "alignment_failed"}, None
    if not is_face_clear(aligned, BLUR_THRESHOLD):
        return {"reason": "blurry"}, None
    embeddings             = system.embeddings_multi_crop(aligned)
    name, consensus, model_results = system.recognize_with_quality(embeddings, frame_q)
    att_status = in_t = out_t = hours = dist = None
    geo_ok = True
    if consensus and name != "Unknown":
        att_status, in_t, out_t, dist = system.mark_attendance_in_out(name, att_lat, att_lng)
        if att_status and att_status.startswith("OUT_OF_RANGE"):
            geo_ok = False
        elif att_status == "OUT" and in_t and out_t:
            hours = round((out_t - in_t).total_seconds() / 3600.0, 2)
            system.save_attendance_session(f"{name}_{in_t.date()}")
    best_score = min((r["score"] for r in model_results.values() if r["score"] is not None), default=1.0)
    return {
        "name": name if consensus else "Unknown", "match_found": consensus,
        "confidence": round(1.0 - best_score, 3), "attendance_status": att_status,
        "in_time":  in_t.strftime("%H:%M:%S")  if in_t  else None,
        "out_time": out_t.strftime("%H:%M:%S") if out_t else None,
        "hours_worked": hours,
        "distance_m": round(dist, 1) if dist is not None else None,
        "geo_ok": geo_ok,
        "details": {"bbox": bbox, "landmark_confidence": round(conf, 3),
                    "frame_quality": round(frame_q, 3), "model_results": model_results},
    }, None

def _process_register_samples(name, samples_b64):
    processed, face_data = [], []
    for idx, b64 in enumerate(samples_b64):
        img = _b64_to_cv2(b64)
        if img is None: continue
        dets = system.detect_faces(img)
        if not dets: continue
        dets.sort(key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)
        aligned, conf, lms = system.align_from_landmarks(img, dets[0]["bbox"], MIN_LANDMARK_CONF_FOR_REGISTER)
        if aligned is None or not is_face_clear(aligned, BLUR_THRESHOLD): continue
        emb = system.embeddings_multi_crop(aligned)
        emb["quality"]   = {"blur_score": calculate_blur_score(aligned), "is_clear": True, "lm_conf": conf}
        emb["landmarks"] = lms
        processed.append(emb)
        face_data.append({"aligned_face": aligned.copy(),
                          "metadata": {"blur_score": calculate_blur_score(aligned),
                                       "landmark_confidence": conf, "sample_number": idx + 1},
                          "user_data": {"name": name}})
        logger.info(f"📸 Sample {len(processed)}/{len(samples_b64)} for {name}")
    return processed, face_data


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    total = sum(system.face_sample_manager.get_sample_count(n) for n in system.db) if system else 0
    return {"service": "Vedra AI V6.2 - SECURE", "status": "operational" if system else "error",
            "worker_port": _worker_port, "registered_users": len(system.db) if system else 0,
            "total_face_samples": total, "models_ready": system.models_ready if system else False,
            "version": "6.2.0-Secure"}

@app.get("/health")
async def health():
    total = sum(system.face_sample_manager.get_sample_count(n) for n in system.db) if system else 0
    return {"status": "operational" if system else "error", "worker_port": _worker_port,
            "models_ready": system.models_ready if system else False,
            "registered_users": len(system.db) if system else 0,
            "total_secure_face_samples": total, "api_security_active": API_KEY is not None}

@app.post("/register", status_code=201, dependencies=[Depends(verify_api_key)])
async def register_user(request: RegisterUserRequest):
    if not system: raise HTTPException(503, "AI Engine not available")
    name = request.name.strip()
    if not name: raise HTTPException(422, "Name required")
    async with _register_lock:
        if name in system.db: raise HTTPException(409, f"User '{name}' already exists")
        processed, face_data = await _run(_process_register_samples, name, request.samples_b64)
        if len(processed) < 3:
            raise HTTPException(422, f"Only {len(processed)}/3 clear samples. Ensure good lighting.")
        user_data = {"name": name, "location": request.location, "face_id": request.face_id,
                     "role": request.role, "country": request.country, "mobile": request.mobile,
                     "email": request.email, "registered_lat": request.registered_lat,
                     "registered_lng": request.registered_lng, "registered_at": datetime.now().isoformat()}
        for fd in face_data: fd["user_data"] = user_data
        def _do_register():
            dup = system.check_duplicate_face(processed[0])
            if dup: return None, dup
            return system.register(name, processed, user_data, face_data), None
        async with _db_lock:
            ok, dup = await _run(_do_register)
        if dup:  raise HTTPException(409, f"Face already registered as '{dup}'")
        if not ok: raise HTTPException(500, "Registration failed")
        count = system.face_sample_manager.get_sample_count(name)
        logger.info(f"✅ '{name}' registered — {count} samples")
        return {"status": "success", "message": f"User '{name}' registered",
                "face_samples_saved": count, "registered_lat": request.registered_lat,
                "registered_lng": request.registered_lng, "geo_fence_radius_m": 500}

@app.post("/recognize", response_model=RecognitionResult, dependencies=[Depends(verify_api_key)])
async def recognize_face(data: RecognizeAttendanceRequest):
    if not system: raise HTTPException(503, "AI Engine not available")
    if not system.db: return RecognitionResult(name="No Users", match_found=False, confidence=0.0)
    frame = _b64_to_cv2(data.image_b64)
    if frame is None: raise HTTPException(400, "Invalid image data")
    result, _ = await _run(_process_frame_recognize, frame, data.attendance_lat, data.attendance_lng)
    if result is None:
        return RecognitionResult(name="Unknown", match_found=False, confidence=0.0,
                                 details={"reason": "No face detected"})
    if "reason" in result and len(result) == 1:
        return RecognitionResult(name="Unknown", match_found=False, confidence=0.0, details=result)
    return RecognitionResult(**sanitize_for_json(result))

@app.post("/mark-attendance", dependencies=[Depends(verify_api_key)])
async def mark_attendance(request: MarkAttendanceRequest):
    if not system: raise HTTPException(503, "AI Engine not available")
    name = request.name.strip()
    if name not in system.db: raise HTTPException(404, "User not found")
    status, in_t, out_t, dist = await _run(
        system.mark_attendance_in_out, name, request.attendance_lat, request.attendance_lng)
    resp = {"name": name, "status": status,
            "in_time":  in_t.strftime("%H:%M:%S")  if in_t  else None,
            "out_time": out_t.strftime("%H:%M:%S") if out_t else None,
            "date":     in_t.strftime("%Y-%m-%d")  if in_t  else None,
            "distance_from_office_m": round(dist, 1) if dist is not None else None}
    if status == "OUT" and in_t and out_t:
        resp["hours_worked"] = round((out_t - in_t).total_seconds() / 3600.0, 2)
        async with _db_lock:
            await _run(system.save_attendance_session, f"{name}_{in_t.date()}")
    elif status.startswith("OUT_OF_RANGE"):
        resp["geo_error"] = f"Rejected — {dist:.0f}m from office (limit: 500m)"
    return resp

@app.get("/users", dependencies=[Depends(verify_api_key)])
async def get_users():
    if not system: raise HTTPException(503, "AI Engine not available")
    users = []
    for name, data in system.db.items():
        ud = data.get("user_data", {})
        users.append({"name": name, "location": ud.get("location", ""), "face_id": ud.get("face_id", ""),
                      "role": ud.get("role", ""), "country": ud.get("country", ""),
                      "mobile": ud.get("mobile", ""), "email": ud.get("email", ""),
                      "registered_lat": ud.get("registered_lat"), "registered_lng": ud.get("registered_lng"),
                      "samples_in_db": len(data.get("samples", [])),
                      "face_samples_on_disk": system.face_sample_manager.get_sample_count(name),
                      "has_best_sample": system.face_sample_manager.get_best_sample_path(name) is not None,
                      "updated_at": data.get("updated_at", "")})
    return {"total": len(users), "users": users}

@app.get("/users/{name}", dependencies=[Depends(verify_api_key)])
async def get_user_details(name: str):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    data, ud = system.db[name], system.db[name].get("user_data", {})
    history  = data.get("history", [])
    return {"name": name, "user_data": ud, "samples_in_db": len(data.get("samples", [])),
            "face_samples_on_disk": system.face_sample_manager.get_sample_count(name),
            "has_best_sample": system.face_sample_manager.get_best_sample_path(name) is not None,
            "attendance_history": history[-10:], "total_attendance_days": len(history),
            "total_hours_worked": sum(h.get("hours_worked", 0) for h in history),
            "updated_at": data.get("updated_at", "")}

@app.post("/update-user", dependencies=[Depends(verify_api_key)])
async def update_user(request: UpdateUserRequest):
    if not system: raise HTTPException(503, "AI Engine not available")
    name = request.name.strip()
    if name not in system.db: raise HTTPException(404, "User not found")
    cur = system.db[name].get("user_data", {})
    updated = {"name": name,
               "location": request.location if request.location is not None else cur.get("location", ""),
               "face_id":  request.face_id  if request.face_id  is not None else cur.get("face_id", ""),
               "role":     request.role     if request.role     is not None else cur.get("role", ""),
               "country":  request.country  if request.country  is not None else cur.get("country", "India"),
               "mobile":   request.mobile   if request.mobile   is not None else cur.get("mobile", ""),
               "email":    request.email    if request.email    is not None else cur.get("email", ""),
               "registered_lat": cur.get("registered_lat"), "registered_lng": cur.get("registered_lng"),
               "registered_at": cur.get("registered_at", datetime.now().isoformat())}
    async with _db_lock:
        system.db[name]["user_data"] = updated
        await _run(system.save_db)
        await _run(system.csv_manager.save_user_list, updated)
    return {"status": "success", "message": f"User '{name}' updated"}

@app.delete("/user/{name}", dependencies=[Depends(verify_api_key)])
async def delete_user(name: str):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    user_dir = system.face_sample_manager.get_user_dir(name)
    if os.path.exists(user_dir): shutil.rmtree(user_dir)
    async with _db_lock:
        del system.db[name]
        await _run(system.save_db)
    return {"message": f"User '{name}' deleted", "face_samples_deleted": True}

@app.get("/face-samples/{name}/best", dependencies=[Depends(verify_api_key)])
async def get_best_face_sample(name: str):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    path = system.face_sample_manager.get_best_sample_path(name)
    if not path: raise HTTPException(404, "No best sample found")
    img = system.face_sample_manager.read_image_encrypted(path)
    if img is None: raise HTTPException(404, "Sample corrupted or decryption failed")
    return {"name": name, "best_sample_b64": _cv2_to_b64(img), "path": path}

@app.get("/face-samples/{name}/all", dependencies=[Depends(verify_api_key)])
async def get_all_face_samples(name: str, limit: int = Query(10, ge=1, le=50)):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    samples_b64 = []
    for p in system.face_sample_manager.list_all_sample_paths(name)[:limit]:
        img = system.face_sample_manager.read_image_encrypted(p)
        if img is not None:
            samples_b64.append({"filename": os.path.basename(p).replace(".enc", ""), "b64": _cv2_to_b64(img)})
    return {"name": name, "count": len(samples_b64), "samples": samples_b64}

@app.get("/face-samples/{name}/download/{filename}", dependencies=[Depends(verify_api_key)])
async def download_face_sample(name: str, filename: str):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    user_dir        = system.face_sample_manager.get_user_dir(name)
    search_filename = filename if filename.endswith(".enc") else filename + ".enc"
    target_path     = None
    for root, _, files in os.walk(user_dir):
        if search_filename in files:
            target_path = os.path.join(root, search_filename)
            break
    if not target_path: raise HTTPException(404, "Sample not found")
    img = system.face_sample_manager.read_image_encrypted(target_path)
    if img is None: raise HTTPException(500, "Decryption failure")
    success, buf = cv2.imencode(".jpg", img)
    if not success: raise HTTPException(500, "Encoding failed")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg",
                             headers={"Content-Disposition": f"attachment; filename={filename.replace('.enc', '')}"})

@app.get("/attendance/today", dependencies=[Depends(verify_api_key)])
async def get_today_attendance():
    if not system: raise HTTPException(503, "AI Engine not available")
    today   = datetime.now().date()
    present = [{"name": s["name"], "in_time": s["in_time"].strftime("%H:%M:%S"),
                "out_time": s["out_time"].strftime("%H:%M:%S") if s["out_time"] else "Working",
                "hours_worked": round(s.get("hours_worked", 0), 2),
                "distance_m": s.get("distance_m", ""), "status": s.get("status", "IN")}
               for k, s in system.attendance_sessions.items() if k.endswith(f"_{today}")]
    return {"date": str(today), "present_count": len(present), "present_users": present}

@app.get("/attendance-sessions", dependencies=[Depends(verify_api_key)])
async def get_active_sessions():
    if not system: raise HTTPException(503, "AI Engine not available")
    active = [{"name": s["name"], "in_time": s["in_time"].strftime("%H:%M:%S"),
                "date": s["in_time"].strftime("%Y-%m-%d")}
              for s in system.attendance_sessions.values() if s["out_time"] is None]
    return {"active_sessions": active, "total_active": len(active)}

@app.get("/attendance/history/{name}", dependencies=[Depends(verify_api_key)])
async def get_attendance_history(name: str, limit: int = Query(50, ge=1, le=500)):
    if not system: raise HTTPException(503, "AI Engine not available")
    if name not in system.db: raise HTTPException(404, "User not found")
    history = system.db[name].get("history", [])
    return {"name": name, "total_records": len(history), "history": history[-limit:],
            "total_hours": sum(h.get("hours_worked", 0) for h in history)}

@app.get("/reports/daily/{date}", dependencies=[Depends(verify_api_key)])
async def daily_report(date: str):
    try: dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError: raise HTTPException(400, "Use YYYY-MM-DD format")
    fp = os.path.join("csv", "daily_attendance", f"{dt.strftime('%d-%m-%Y')}.csv")
    if not os.path.exists(fp): return {"error": f"No report for {date}", "data": []}
    with open(fp, encoding="utf-8") as f: rows = list(csv.DictReader(f))
    return {"date": date, "records": rows, "total_records": len(rows)}

@app.get("/reports/monthly/{year}/{month}", dependencies=[Depends(verify_api_key)])
async def monthly_report(year: int, month: int):
    fp = os.path.join("csv", "monthly_report", f"{year}-{month:02d}.csv")
    if not os.path.exists(fp): return {"error": f"No report for {year}-{month:02d}", "data": []}
    with open(fp, encoding="utf-8") as f: rows = list(csv.DictReader(f))
    return {"year_month": f"{year}-{month:02d}", "records": rows}

@app.get("/reports/face-id/{face_id}", dependencies=[Depends(verify_api_key)])
async def report_by_face_id(face_id: str):
    fp = os.path.join("csv", "attendance_all.csv")
    if not os.path.exists(fp): return {"face_id": face_id, "records": [], "total": 0}
    with open(fp, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("face_id", "").strip() == face_id.strip()]
    return {"face_id": face_id, "records": rows, "total": len(rows)}

@app.get("/reports/download/{report_type}", dependencies=[Depends(verify_api_key)])
async def download_csv(report_type: str, date: str = Query(None),
                       year: int = Query(None), month: int = Query(None), face_id: str = Query(None)):
    file_map = {"all": os.path.join("csv", "attendance_all.csv"),
                "users": os.path.join("csv", "user_list.csv"),
                "daily_summary": os.path.join("csv", "daily_summary.csv"),
                "monthly_summary": os.path.join("csv", "monthly_summary.csv")}
    if report_type in file_map:
        fp = file_map[report_type]
        if not os.path.exists(fp): raise HTTPException(404, f"Report '{report_type}' not found")
        return FileResponse(fp, media_type="text/csv", filename=os.path.basename(fp))
    if report_type == "daily" and date:
        try: dt = datetime.strptime(date, "%Y-%m-%d")
        except ValueError: raise HTTPException(400, "date must be YYYY-MM-DD")
        fp = os.path.join("csv", "daily_attendance", f"{dt.strftime('%d-%m-%Y')}.csv")
        if not os.path.exists(fp): raise HTTPException(404, "Daily report not found")
        return FileResponse(fp, media_type="text/csv", filename=os.path.basename(fp))
    if report_type == "monthly" and year and month:
        fp = os.path.join("csv", "monthly_report", f"{year}-{month:02d}.csv")
        if not os.path.exists(fp): raise HTTPException(404, "Monthly report not found")
        return FileResponse(fp, media_type="text/csv", filename=os.path.basename(fp))
    if report_type == "face_id" and face_id:
        fp = os.path.join("csv", "attendance_all.csv")
        if not os.path.exists(fp): raise HTTPException(404, "attendance_all.csv not found")
        output = io.StringIO()
        with open(fp, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(output, fieldnames=reader.fieldnames or [])
            writer.writeheader()
            for row in reader:
                if row.get("face_id", "").strip() == face_id.strip(): writer.writerow(row)
        output.seek(0)
        return StreamingResponse(io.BytesIO(output.getvalue().encode()), media_type="text/csv",
                                 headers={"Content-Disposition": f"attachment; filename=face_{face_id}.csv"})
    raise HTTPException(400, "Invalid report_type or missing parameters")

@app.get("/dashboard-stats", dependencies=[Depends(verify_api_key)])
async def dashboard_stats():
    if not system: raise HTTPException(503, "AI Engine not available")
    total = sum(system.face_sample_manager.get_sample_count(n) for n in system.db)
    today = datetime.now().date()
    att_today   = sum(1 for k, s in system.attendance_sessions.items()
                      if k.endswith(f"_{today}") and s.get("out_time"))
    hours_today = sum(s.get("hours_worked", 0) for k, s in system.attendance_sessions.items()
                      if k.endswith(f"_{today}") and s.get("out_time"))
    active = sum(1 for s in system.attendance_sessions.values() if s.get("status") == "IN")
    return {"total_users": len(system.db), "total_face_samples": total, "active_sessions": active,
            "attendance_today": att_today, "total_hours_today": round(hours_today, 2),
            "models_ready": system.models_ready, "worker_port": _worker_port}

@app.post("/generate-report", dependencies=[Depends(verify_api_key)])
async def generate_report(date: str = Query(None)):
    if not system: raise HTTPException(503, "AI Engine not available")
    report_date = datetime.strptime(date, "%Y-%m-%d").date() if date else datetime.now().date()
    present, absent = await _run(system.csv_manager.generate_daily_report_from_sessions, system, report_date)
    total = present + absent
    return {"date": str(report_date), "present_count": present, "absent_count": absent,
            "total_users": total, "attendance_percentage": round(present / total * 100, 2) if total else 0}

@app.post("/draw-landmarks", dependencies=[Depends(verify_api_key)])
async def draw_landmarks_api(data: ImageData):
    if not system: raise HTTPException(503, "AI Engine not available")
    frame = _b64_to_cv2(data.image_b64)
    if frame is None: raise HTTPException(400, "Invalid image")
    def _draw():
        for det in system.detect_faces(frame):
            bbox = det["bbox"]
            _, conf, lms = system.align_from_landmarks(frame, bbox, MIN_LANDMARK_CONF_FOR_ATTENDANCE)
            if lms is not None:
                x1, y1, x2, y2 = expand_to_square(bbox[0], bbox[1], bbox[2], bbox[3],
                                                   frame.shape[1], frame.shape[0], ROI_EXPAND)
                draw_landmarks_on_frame(frame, lms, x1, y1)
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), (0,255,0), 2)
        return _cv2_to_b64(frame)
    return {"annotated_image": await _run(_draw)}

@app.get("/csv-structure", dependencies=[Depends(verify_api_key)])
async def csv_structure():
    return {"csv_directory": "csv/",
            "files": {"registration_data.csv": "All registrations",
                      "user_list.csv": "Master user list",
                      "attendance_all.csv": "Complete attendance records",
                      "daily_summary.csv": "Daily summary",
                      "monthly_summary.csv": "Monthly totals",
                      "user_wise_attendance/": "Per-user CSVs",
                      "daily_attendance/": "Per-day CSVs",
                      "monthly_report/": "Monthly detail reports"},
            "face_samples_directory": FACE_SAMPLES_DIR}


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("VEDRA_WORKER_PORT", os.environ.get("PORT", 8000)))
    uvicorn.run("v6_2_fapi_secure:app", host="0.0.0.0", port=port,
                reload=False, workers=1, loop="asyncio", log_level="info")
