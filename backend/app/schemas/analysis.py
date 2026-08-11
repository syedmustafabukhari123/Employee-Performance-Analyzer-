from typing import Dict
from pydantic import BaseModel, Field, field_validator, model_validator

class AnalyzeRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Numerical values keyed by the selected feature names.", examples=[{"tasks_completed": 40}])

    @model_validator(mode="before")
    @classmethod
    def accept_flat_feature_payload(cls, values):
        """Accept both {features: {...}} and a direct feature dictionary in Swagger."""
        if isinstance(values, dict) and "features" not in values:
            return {"features": values}
        return values

    @field_validator("features")
    @classmethod
    def finite_values(cls, values):
        if not values: raise ValueError("At least one feature value is required.")
        if any(not float("-inf") < value < float("inf") for value in values.values()): raise ValueError("Feature values must be finite numbers.")
        return values
