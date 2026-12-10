from pathlib import Path

import pytest

from backend.app.model import VehicleIDS
from backend.app.repository import AlertRepository
from backend.app.tools import ToolService


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def ids() -> VehicleIDS:
    return VehicleIDS(ROOT)


@pytest.fixture(scope="session")
def repository(ids: VehicleIDS) -> AlertRepository:
    return AlertRepository(ROOT, ids)


@pytest.fixture(scope="session")
def tools(repository: AlertRepository, ids: VehicleIDS) -> ToolService:
    return ToolService(repository, ids)
