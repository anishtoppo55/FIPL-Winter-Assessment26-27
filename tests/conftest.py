"""No test may reach the network. Any socket connection or DNS lookup is refused and fails the test,
even when it happens on a worker thread whose error the code under test would swallow."""
import socket

import pytest

_attempts: list[str] = []


def _blocked(name):
    def guard(*args, **kwargs):
        _attempts.append(f"{name}{args[1:] if name.startswith('socket.') else args}")
        raise OSError(f"network disabled in tests: {name}")
    return guard


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    _attempts.clear()
    monkeypatch.setattr(socket.socket, "connect", _blocked("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", _blocked("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", _blocked("getaddrinfo"))
    yield
    if _attempts:
        pytest.fail(f"test attempted network access: {_attempts[:3]}")
