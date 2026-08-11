from fastapi import APIRouter, HTTPException
from app.schemas.analysis import AnalyzeRequest
from app.services.analysis_service import metadata, analyze, ModelUnavailableError
router = APIRouter(tags=["analysis"])
def get_meta():
    try: return metadata()
    except ModelUnavailableError as exc: raise HTTPException(503, str(exc))
@router.get("/pca/summary")
def pca_summary():
    m=get_meta(); n=m["number_of_pca_components"]
    return {"original_features": m["original_features"], "selected_features": len(m["selected_features"]), "feature_names":m["selected_features"], "feature_input_metadata":m["feature_input_metadata"], "components":n, "variance_explained":m["cumulative_explained_variance"][n-1], "variance_retention_target":m["variance_retention_target"]}
@router.get("/pca/explained-variance")
def variance():
    m=get_meta(); return {"components":[{"component":i+1,"explained_variance":v,"explained_variance_ratio":m["explained_variance_ratio"][i],"cumulative_variance":m["cumulative_explained_variance"][i]} for i,v in enumerate(m["explained_variance"])]}
@router.get("/pca/components")
def components():
    m=get_meta(); return {"components":m["component_loadings"]}
@router.get("/clusters/summary")
def clusters():
    m=get_meta(); return {"total_employees":m["dataset"]["rows_after_duplicate_removal"],"clusters":m["selected_k"],"cluster_distribution":m["cluster_summary"],"silhouette_score":m["silhouette_score"],"kmeans_inertia":m["kmeans_inertia"],"selected_pca_components":m["number_of_pca_components"],"variance_retained":m["cumulative_explained_variance"][m["number_of_pca_components"]-1]}
@router.post("/analyze")
def analyze_employee(request: AnalyzeRequest):
    try: return analyze(request.features)
    except (ModelUnavailableError, ValueError) as exc: raise HTTPException(422 if isinstance(exc,ValueError) else 503, str(exc))
