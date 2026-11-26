import json
import socket
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Unit tests must never touch the network."""

    def guard(*args, **kwargs):
        raise RuntimeError("network access attempted in a unit test")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def fixtures_dir():
    return FIX


@pytest.fixture
def llm_responses():
    return json.loads((FIX / "llm_responses.json").read_text())
