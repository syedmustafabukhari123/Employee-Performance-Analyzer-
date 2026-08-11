import numpy as np
from sklearn.decomposition import PCA

def components_needed(cumulative, target: float) -> int:
    return int(np.searchsorted(cumulative, target) + 1)

def fit_pca(X_scaled, target: float, fixed_components: int | None = None):
    full = PCA().fit(X_scaled)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    n_components = fixed_components or components_needed(cumulative, target)
    if not 1 <= n_components <= X_scaled.shape[1]:
        raise ValueError(f"PCA_COMPONENTS must be between 1 and {X_scaled.shape[1]}.")
    pca = PCA(n_components=n_components).fit(X_scaled)
    return pca, full, cumulative, n_components

def loading_summary(pca, features):
    result = {}
    for index, row in enumerate(pca.components_, 1):
        pairs = [{"feature": f, "loading": round(float(v), 6)} for f, v in zip(features, row)]
        result[f"PC{index}"] = {
            "loadings": pairs,
            "top_positive_features": sorted(pairs, key=lambda x: x["loading"], reverse=True)[:3],
            "top_negative_features": sorted(pairs, key=lambda x: x["loading"])[:3],
        }
    return result
