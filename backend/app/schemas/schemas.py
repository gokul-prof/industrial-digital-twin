from pydantic import BaseModel, Field, model_validator


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class MachineIn(BaseModel):
    code: str = Field(pattern=r"^[A-Za-z0-9-]{2,32}$")
    name: str = Field(min_length=2, max_length=100)
    profile: str = Field(pattern=r"^(pump|compressor|motor|spindle|fan)$")
    location: str = Field("Plant A", max_length=100)
    life_hours: float = Field(800, ge=100, le=5000)


class MachineEdit(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    location: str = Field(max_length=100)


class AI4IFeaturesIn(BaseModel):
    machine_label: str = Field("AI4I-Query", min_length=1, max_length=64)
    machine_id: int | None = None
    product_type: str = Field("M", pattern=r"^[LMH]$")
    air_temperature: float = Field(ge=250, le=350, description="Air temperature [K]")
    process_temperature: float = Field(ge=250, le=400, description="Process temperature [K]")
    rotational_speed: float = Field(ge=0, le=10000, description="Rotational speed [rpm]")
    torque: float = Field(ge=0, le=200, description="Torque [Nm]")
    tool_wear: float = Field(ge=0, le=500, description="Tool wear [min]")


class IMSFeaturesIn(BaseModel):
    machine_label: str = Field("IMS-Bearing", min_length=1, max_length=64)
    machine_id: int | None = None
    features: dict[str, float] | None = None
    sample_index: int | None = Field(None, ge=0, description="Optional index from preprocessed NASA IMS feature table")


class CMAPSSRulIn(BaseModel):
    engine_id: str = Field("Engine-1", min_length=1, max_length=64)
    machine_id: int | None = None
    subset: str = Field("FD001", pattern=r"^FD00[1-4]$")
    unit_number: int | None = Field(None, ge=1, description="Optional test unit ID from NASA C-MAPSS test file")
    sequence: list[dict[str, float]] | None = None


class TrainFailureIn(BaseModel):
    test_size: float = Field(0.2, ge=0.1, le=0.4)
    random_state: int = Field(42, ge=0, le=10000)


class TrainAnomalyIn(BaseModel):
    contamination: float = Field(0.03, gt=0.001, le=0.25)
    healthy_fraction: float = Field(0.5, ge=0.2, le=0.8)
    max_files: int | None = Field(None, ge=20, le=50000)
    random_state: int = Field(42, ge=0, le=10000)


class TrainRulIn(BaseModel):
    subset: str = Field("FD001", pattern=r"^FD00[1-4]$")
    sequence_length: int = Field(30, ge=10, le=80)
    rul_cap: int = Field(125, ge=50, le=250)
    epochs: int = Field(20, ge=1, le=100)
    batch_size: int = Field(64, ge=16, le=256)
    random_state: int = Field(42, ge=0, le=10000)


class SimulationIn(BaseModel):
    interval_seconds: float | None = Field(None, ge=1, le=60)
    hours_per_tick: float | None = Field(None, ge=0.1, le=5)


class Weights(BaseModel):
    sensors: float = Field(ge=0, le=1)
    trend: float = Field(ge=0, le=1)
    load: float = Field(ge=0, le=1)


class Categories(BaseModel):
    excellent: float = Field(ge=1, le=100)
    good: float = Field(ge=1, le=100)
    warning: float = Field(ge=1, le=100)


class Risk(BaseModel):
    warning: float = Field(gt=0, lt=1)
    critical: float = Field(gt=0, le=1)


class HealthConfig(BaseModel):
    weights: Weights
    categories: Categories
    risk: Risk

    @model_validator(mode="after")
    def ordered(self):
        c = self.categories
        if not (c.excellent > c.good > c.warning):
            raise ValueError("Categories must satisfy excellent > good > warning")
        if self.risk.warning >= self.risk.critical:
            raise ValueError("Warning risk must be below critical risk")
        if sum(self.weights.model_dump().values()) <= 0:
            raise ValueError("At least one weight must be positive")
        return self


class SettingsIn(BaseModel):
    interval: float = Field(ge=1, le=60)
    hours_per_tick: float = Field(ge=0.1, le=5)
    health: HealthConfig
