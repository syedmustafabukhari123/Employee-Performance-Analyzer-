# Employee Performance Pattern Analysis: PCA + K-Means

An educational FastAPI and vanilla JavaScript application for discovering employee-performance patterns without predicting a rating. It uses `Dataset/structured_data.csv`, selected automatically from the `Dataset/` directory because it contains the requested structured productivity and quality measures. Its `employee_id` is removed as an identifier and `performance_rating` is retained outside the unsupervised pipeline.

## Start

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
Set-Location backend
python -m app.ml.train
uvicorn app.main:app --reload
```

Open `frontend/index.html` in a browser, or serve the project directory with a static server. Interactive API documentation is at `http://127.0.0.1:8000/docs`. Run tests from `backend/` with `pytest`.

## Pipeline

```mermaid
flowchart LR
  A[Raw employee data] --> B[Remove duplicates and impute medians]
  B --> C[Select numeric non-ID non-label features]
  C --> D[StandardScaler]
  D --> E[PCA variance analysis]
  E --> F[Retained principal components]
  F --> G[K-Means and silhouette selection]
  G --> H[Cluster interpretation in original feature space]
```

The training script discovers CSV/Excel files, logs their shape, types, missing values, duplicates, numeric/categorical columns, selected features, removed features, PCA retention, and clustering scores. It is configured to retain six PCA components, a deliberate dimensionality-reduction tradeoff; the final retained variance is calculated and shown in metadata/API responses. Configuration is supplied through `.env.example` variables; paths use `pathlib`.

## Core ideas

**Variance** is the spread of values. **Covariance** indicates whether two measurements tend to change together. Standardization converts every feature to a common scale using `(value - mean) / standard deviation`; otherwise large-unit features can dominate PCA variance.

PCA is not feature selection. Feature selection chooses existing columns, while PCA creates new columns from weighted combinations:

```text
Feature selection: tasks_completed, efficiency_score -> smaller original set
PCA: tasks_completed, efficiency_score, ... -> PC1, PC2, PC3
```

Conceptually, PCA standardizes data, forms a covariance matrix, finds eigenvectors (directions) and eigenvalues (variance on each direction), ranks directions by eigenvalue, then projects data onto the retained directions. Explained variance ratio is each eigenvalue divided by the sum of eigenvalues. PC1 captures the most variance; PC2 captures the next largest independent direction.

This project fits PCA using only X, and K-Means also uses only the reduced X. A rating/label is never scaled, transformed, or clustered. PCA reduces dimensions; K-Means forms similarity groups. Component interpretations are based on actual positive and negative loading values, not manually assigned labels.

## Outputs and API

Training saves `scaler.joblib`, `imputer.joblib`, `pca.joblib`, `kmeans.joblib`, `metadata.json`, and a cumulative-variance plot under `backend/models/`. These artifacts are ignored by Git. Metadata records dataset inspection, features, PCA eigenvalue-related variance, cumulative ratios, component loadings, K evaluations, selected K, cluster statistics, and coordinates.

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Service/model readiness |
| `GET /api/v1/pca/summary` | Features, retained components, variance |
| `GET /api/v1/pca/explained-variance` | Per-component and cumulative variance |
| `GET /api/v1/pca/components` | Loading matrix and strongest contributors |
| `GET /api/v1/clusters/summary` | Distribution, statistics, silhouette and inertia |
| `POST /api/v1/analyze` | Transform a new feature dictionary and assign cluster |

The analysis form is generated from the trained feature metadata. Inference uses only `imputer.transform`, `scaler.transform`, `pca.transform`, and `kmeans.predict`: it never refits models.

## Limitations and next steps

PCA is linear, sensitive to unusual values, and its components may not have simple business names. K-Means favors compact, roughly spherical groups and requires an evaluated K. Future work can add outlier review, compare alternative clustering algorithms, merge compatible behavioral/audio datasets after validating their shared entity keys, and use ratings only for post-training cluster comparison.
