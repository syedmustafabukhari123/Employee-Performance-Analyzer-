import json
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from app.config import MODEL_DIR

class ModelUnavailableError(RuntimeError): pass

@lru_cache
def artifacts():
    try:
        return (joblib.load(MODEL_DIR / "scaler.joblib"), joblib.load(MODEL_DIR / "pca.joblib"),
                joblib.load(MODEL_DIR / "kmeans.joblib"), joblib.load(MODEL_DIR / "imputer.joblib"),
                json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ModelUnavailableError("Models have not been trained. Run: python -m app.ml.train") from exc

def metadata(): return artifacts()[4]

def analyze(values: dict):
    scaler, pca, kmeans, imputer, meta = artifacts()
    features = meta["selected_features"]
    missing = set(features) - set(values)
    if missing: raise ValueError("Missing required features: " + ", ".join(sorted(missing)))
    row = pd.DataFrame([[values[f] for f in features]], columns=features)
    imputed = pd.DataFrame(imputer.transform(row), columns=features)
    transformed = pca.transform(scaler.transform(imputed))[0]
    cluster = int(kmeans.predict([transformed])[0])
    summary = meta["cluster_summary"][str(cluster)]
    employee_description = f"Based on the submitted measurements, this employee is most similar to Cluster {cluster}. " + summary["description"]
    return {"pca_coordinates": {f"PC{i+1}": round(float(v), 5) for i, v in enumerate(transformed)}, "cluster": cluster,
            "employee_description": employee_description, "cluster_description": summary["description"], "cluster_characteristics": summary["characteristics"],
            "cluster_statistics": summary["statistics"]}
