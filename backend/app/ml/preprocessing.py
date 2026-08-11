import logging
import re
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
TARGET_PATTERN = re.compile(r"(performance|rating|target|label|class|outcome)", re.I)
ID_PATTERN = re.compile(r"(^id$|_id$|identifier|serial|index|employee.?number)", re.I)

def clean_and_select_features(df: pd.DataFrame):
    cleaned = df.drop_duplicates().copy()
    numeric = cleaned.select_dtypes(include="number").columns.tolist()
    removed = [c for c in cleaned.columns if c not in numeric or TARGET_PATTERN.search(c) or ID_PATTERN.search(c)]
    features = [c for c in numeric if c not in removed]
    if len(features) < 2:
        raise ValueError("At least two non-identifier numerical features are required for PCA.")
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(cleaned[features]), columns=features, index=cleaned.index)
    logger.info("Selected PCA features: %s; removed: %s", features, removed)
    return cleaned, X, features, removed, imputer

def fit_scaler(X: pd.DataFrame):
    scaler = StandardScaler()
    return scaler, scaler.fit_transform(X)
