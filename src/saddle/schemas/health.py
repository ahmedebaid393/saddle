from typing import Literal

from pydantic import BaseModel

DependencyStatus = Literal["ok", "error"]
OverallHealthStatus = Literal["ok", "degraded"]


class HealthResponse(BaseModel):
    status: OverallHealthStatus
    app_name: str
    environment: str
    database: DependencyStatus
    redis: DependencyStatus
