"""Tests for package configuration and the CLI entry point.

These never touch the network: ``test_main_builds_prompt_without_proxy`` stubs
``cli.run_agent`` so ``main()`` can be verified without a running LLM proxy.
"""

from openai import OpenAI

import coding_agent
from coding_agent import cli, config


def test_api_key_is_set():
    assert config.API_KEY.strip()


def test_base_url():
    assert config.BASE_URL == "http://localhost:9931/v1"


def test_model():
    # ``config.py:MODEL`` may be None (auto-discovery) or a specific, non-empty
    # string (ask the proxy for that model).
    assert config.MODEL is None or config.MODEL.strip()


def test_client_is_openai_instance():
    assert isinstance(config.client, OpenAI)


def test_default_prompt_nonempty():
    assert cli.DEFAULT_PROMPT.strip()


def test_public_api_is_exported():
    for name in (
        "run_agent",
        "TOOLS",
        "execute_tool",
        "resolve_max_context",
        "MODEL",
        "client",
        "main",
    ):
        assert name in coding_agent.__all__
        assert hasattr(coding_agent, name)


def test_version_is_declared():
    assert coding_agent.__version__ == "0.1.0"


def test_main_builds_prompt_without_proxy(monkeypatch):
    """``main()`` assembles the task prompt without needing a proxy."""
    captured = {}

    def fake_run_agent(prompt):
        captured["prompt"] = prompt

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    cli.main()

    prompt = captured["prompt"]
    assert cli.DEFAULT_PROMPT in prompt
    assert "The working directory is" in prompt
    assert "Read AGENTS.md if it exists." in prompt
