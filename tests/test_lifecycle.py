"""Check package imports and client creation."""

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from aiutils import clients


@pytest.fixture
def import_request():
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "BRAVE_API_KEY"):
        env.pop(key, None)
    return {
        "args": [sys.executable, "-c", "import aiutils"],
        "env": env,
        "capture_output": True,
        "text": True,
        "check": False,
    }


def test_package_import_needs_no_credentials(import_request):
    """GIVEN no API keys. WHEN the package is imported. THEN the import succeeds."""
    result = subprocess.run(**import_request)
    expected = 0
    assert result.returncode == expected


@pytest.fixture
def sdk_pair(monkeypatch):
    sync = Mock(side_effect=lambda **kwargs: Mock(max_retries=0))
    asynchronous = Mock(side_effect=lambda **kwargs: Mock(max_retries=0))
    monkeypatch.setattr(clients, "OpenAI", sync)
    monkeypatch.setattr(clients, "AsyncOpenAI", asynchronous)
    return sync, asynchronous


@pytest.fixture
def prior_client(sdk_pair):
    return clients.make_client()


def test_default_client_transport_is_separate(prior_client):
    """GIVEN an existing client. WHEN another is created. THEN its client transport is separate."""
    result = clients.make_client()
    expected = prior_client.client
    assert result.client is not expected


def test_default_async_client_transport_is_separate(prior_client):
    """GIVEN an existing client. WHEN another is created. THEN its async_client transport is separate."""
    result = clients.make_client()
    expected = prior_client.async_client
    assert result.async_client is not expected


@pytest.mark.parametrize("vendor,key,url", [
    ("openai", "OPENAI_API_KEY", None),
    ("google", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    ("brave", "BRAVE_API_KEY", "https://api.search.brave.com/res/v1"),
])
@pytest.mark.parametrize("index", [0, 1])
def test_default_transports_use_vendor(sdk_pair, vendor, key, url, index):
    """GIVEN a vendor. WHEN a client is created. THEN its transport has the vendor settings."""
    clients.make_client(vendor)
    expected = {"api_key": os.environ[key], "base_url": url, "max_retries": 0}
    assert sdk_pair[index].call_args.kwargs == expected


@pytest.fixture
def partial_client(sdk_pair, transport):
    supplied = Mock(max_retries=0)
    return {transport: supplied}, supplied


def test_factory_retains_supplied_client_transport(sdk_pair):
    """GIVEN a supplied client transport. WHEN a client is created. THEN that transport is retained."""
    supplied = Mock(max_retries=0)
    result = clients.make_client(client=supplied)
    assert result.client is supplied


def test_factory_retains_supplied_async_client_transport(sdk_pair):
    """GIVEN a supplied async_client transport. WHEN a client is created. THEN that transport is retained."""
    supplied = Mock(max_retries=0)
    result = clients.make_client(async_client=supplied)
    assert result.async_client is supplied


@pytest.fixture
def invalid_transport(sdk_pair):
    options = {"client": Mock(max_retries=2)}
    return options, sdk_pair


def test_invalid_transport_precedes_sdk_creation(invalid_transport):
    """GIVEN an invalid transport. WHEN a client is created. THEN no SDK client is created."""
    options, constructors = invalid_transport
    with pytest.raises(ValueError):
        clients.make_client(**options)
    expected = (0, 0)
    actual = tuple(constructor.call_count for constructor in constructors)
    assert actual == expected
