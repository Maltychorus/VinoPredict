"""Shared training and inference feature contract."""

from pydantic import BaseModel, ConfigDict, Field

FEATURES = (
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "ph", "sulphates", "alcohol",
)
LABELS = ("low", "middle", "high")
SCHEMA_VERSION = 1


class WineFeatures(BaseModel):
    """Chemical measurements in the original WineQT dataset units."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    fixed_acidity: float = Field(ge=0)
    volatile_acidity: float = Field(ge=0)
    citric_acid: float = Field(ge=0)
    residual_sugar: float = Field(ge=0)
    chlorides: float = Field(ge=0)
    free_sulfur_dioxide: float = Field(ge=0)
    total_sulfur_dioxide: float = Field(ge=0)
    density: float = Field(gt=0)
    ph: float = Field(ge=0, le=14)
    sulphates: float = Field(ge=0)
    alcohol: float = Field(ge=0, le=100)


class Prediction(BaseModel):
    predicted_quality: str
    class_probabilities: dict[str, float]
    model_name: str
