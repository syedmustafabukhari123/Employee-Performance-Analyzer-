import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def choose_k(X, k_min: int, k_max: int):
    max_k = min(k_max, len(X) - 1)
    candidates = []
    for k in range(k_min, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        candidates.append({"k": k, "inertia": float(model.inertia_), "silhouette_score": float(silhouette_score(X, model.labels_))})
    if not candidates:
        raise ValueError("Not enough records to evaluate K-Means clusters.")
    best = max(candidates, key=lambda item: item["silhouette_score"])
    model = KMeans(n_clusters=best["k"], random_state=42, n_init=10).fit(X)
    return model, candidates, best

def cluster_statistics(X, labels):
    table = X.copy()
    table["cluster"] = labels
    output = {}
    global_means = X.mean()
    global_stds = X.std().replace(0, 1)
    for cluster, group in table.groupby("cluster"):
        feature_values = group.drop(columns="cluster")
        means = feature_values.mean()
        relative = means.sub(global_means).div(global_stds)
        high = relative.sort_values(ascending=False).head(3)
        low = relative.sort_values().head(3)
        def characteristic(feature, direction):
            cluster_mean = float(means[feature])
            overall_mean = float(global_means[feature])
            percentage = ((cluster_mean - overall_mean) / abs(overall_mean) * 100) if overall_mean else 0.0
            return {"feature": feature, "direction": direction, "cluster_mean": round(cluster_mean, 3),
                    "overall_mean": round(overall_mean, 3), "percentage_difference": round(percentage, 1),
                    "standardized_difference": round(float(relative[feature]), 3)}
        above = [characteristic(feature, "above average") for feature in high.index]
        below = [characteristic(feature, "below average") for feature in low.index]
        above_text = ", ".join(f"{item['feature'].replace('_', ' ')} ({item['percentage_difference']:+.1f}%)" for item in above)
        below_text = ", ".join(f"{item['feature'].replace('_', ' ')} ({item['percentage_difference']:+.1f}%)" for item in below)
        feature_stats = {feature: {"mean": round(float(feature_values[feature].mean()), 3),
                                   "median": round(float(feature_values[feature].median()), 3),
                                   "min": round(float(feature_values[feature].min()), 3),
                                   "max": round(float(feature_values[feature].max()), 3)} for feature in X.columns}
        output[str(cluster)] = {"count": len(group), "percentage": round(100 * len(group) / len(table), 2),
            "means": {k: round(float(v), 3) for k, v in means.items()},
            "characteristics": {"above_average": above, "below_average": below},
            "description": "This employee pattern is most associated with above-average " + above_text + ". "
                           "Relative to the full employee dataset, it is also associated with below-average " + below_text + ". "
                           "These are group characteristics, not individual performance ratings.",
            "statistics": feature_stats}
    return output
