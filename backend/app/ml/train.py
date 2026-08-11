"""Run with: python -m app.ml.train from the backend directory."""
import json, logging
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from app.config import DATA_DIR, DATA_PATH, MODEL_DIR, PCA_VARIANCE_TARGET, PCA_COMPONENTS, K_MIN, K_MAX
from app.utils.data_loader import find_dataset, load_dataset, inspect_dataset
from app.ml.preprocessing import clean_and_select_features, fit_scaler
from app.ml.pca_model import fit_pca, loading_summary
from app.ml.clustering import choose_k, cluster_statistics

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

def main():
    path = find_dataset(DATA_DIR, DATA_PATH)
    df = load_dataset(path); inspection = inspect_dataset(df)
    cleaned, X, features, removed, imputer = clean_and_select_features(df)
    scaler, scaled = fit_scaler(X)
    pca, full_pca, cumulative, n = fit_pca(scaled, PCA_VARIANCE_TARGET, PCA_COMPONENTS)
    reduced = pca.transform(scaled)
    kmeans, k_metrics, best = choose_k(reduced, K_MIN, K_MAX)
    labels = kmeans.labels_; stats = cluster_statistics(X, labels)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib"); joblib.dump(pca, MODEL_DIR / "pca.joblib")
    joblib.dump(kmeans, MODEL_DIR / "kmeans.joblib"); joblib.dump(imputer, MODEL_DIR / "imputer.joblib")
    metadata = {"dataset": {"path": str(path), **inspection, "rows_after_duplicate_removal": len(cleaned)},
        "selected_features": features, "removed_columns": removed, "original_features": len(inspection["numerical_columns"]),
        "feature_input_metadata": {feature: {"minimum": round(float(X[feature].min()), 3), "maximum": round(float(X[feature].max()), 3), "example": round(float(X[feature].median()), 3)} for feature in features},
        "number_of_pca_components": n, "component_selection_method": "fixed configuration",
        "variance_retention_target": PCA_VARIANCE_TARGET,
        "explained_variance": [float(x) for x in full_pca.explained_variance_],
        "explained_variance_ratio": [float(x) for x in full_pca.explained_variance_ratio_],
        "cumulative_explained_variance": [float(x) for x in cumulative], "component_loadings": loading_summary(pca, features),
        "selected_k": best["k"], "clustering_metrics": k_metrics, "silhouette_score": best["silhouette_score"], "kmeans_inertia": float(kmeans.inertia_),
        "cluster_summary": stats, "pca_coordinates": reduced[:, :3].tolist(), "labels": labels.tolist()}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plt.figure(); plt.bar(range(1, len(full_pca.explained_variance_ratio_)+1), full_pca.explained_variance_ratio_); plt.xlabel("Components"); plt.ylabel("Explained variance ratio"); plt.tight_layout(); plt.savefig(MODEL_DIR / "explained_variance.png"); plt.close()
    plt.figure(); plt.plot(range(1, len(cumulative)+1), cumulative, marker="o"); plt.axhline(PCA_VARIANCE_TARGET, color="r", linestyle="--"); plt.xlabel("Components"); plt.ylabel("Cumulative explained variance"); plt.tight_layout(); plt.savefig(MODEL_DIR / "cumulative_variance.png"); plt.close()
    if reduced.shape[1] >= 2:
        plt.figure(); plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, s=10, cmap="viridis"); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout(); plt.savefig(MODEL_DIR / "pc1_vs_pc2_clusters.png"); plt.close()
    if reduced.shape[1] >= 3:
        fig=plt.figure(); ax=fig.add_subplot(projection="3d"); ax.scatter(reduced[:,0],reduced[:,1],reduced[:,2],c=labels,s=8,cmap="viridis"); ax.set(xlabel="PC1",ylabel="PC2",zlabel="PC3"); plt.tight_layout(); plt.savefig(MODEL_DIR / "pca_3d_clusters.png"); plt.close()
    logger.info("Training complete. Fixed %s PCA components retain %.2f%% variance; K=%s, silhouette=%.3f", n, cumulative[n-1]*100, best["k"], best["silhouette_score"])

if __name__ == "__main__": main()
