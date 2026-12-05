import pytest

from atlas.config import get_settings
from atlas.llm import get_chat_model


def test_chat_model_is_built_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("CHAT_MODEL", "test-model")
    get_settings.cache_clear()

    model = get_chat_model()

    assert model.model_name == "test-model"
    assert model.use_responses_api is True
    get_settings.cache_clear()
