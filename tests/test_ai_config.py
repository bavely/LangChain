import importlib

import pytest
from langchain_openai import ChatOpenAI


def test_get_llm_prefers_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("AZURE_AI_PROJECT_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)

    module = importlib.import_module("my")
    llm = module.get_llm()

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-4o-mini"
