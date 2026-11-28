
from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


class PredictionResponse(BaseModel):

    request_id: str

    prediction: int

    species: str

    model_name: str

    model_version: str


class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    model_name: str

    model_version: str
