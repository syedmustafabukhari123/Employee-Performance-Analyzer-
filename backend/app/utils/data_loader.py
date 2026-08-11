"""Dataset discovery and inspection utilities."""
from pathlib import Path
import pandas as pd

def find_dataset(data_dir: Path, explicit_path: str = "") -> Path:
    if explicit_path:
        return Path(explicit_path)
    files = [*data_dir.glob("*.csv"), *data_dir.glob("*.xlsx"), *data_dir.glob("*.xls")]
    if not files:
        raise FileNotFoundError(f"No CSV or Excel file found in {data_dir}")
    # Prefer the directly performance-oriented structured source when it exists.
    return next((p for p in files if "structured" in p.stem.lower()), files[0])

def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)

def inspect_dataset(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df), "columns": len(df.columns), "column_names": df.columns.tolist(),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": df.isna().sum().astype(int).to_dict(), "duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
    }
