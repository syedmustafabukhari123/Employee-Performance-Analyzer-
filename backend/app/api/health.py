from fastapi import APIRouter
from app.services.analysis_service import artifacts, ModelUnavailableError
router = APIRouter(tags=["health"])
@router.get("/health")
def health():
    try: artifacts(); return {"status": "ok", "models_loaded": True}
    except ModelUnavailableError as exc: return {"status": "not_ready", "models_loaded": False, "detail": str(exc)}
