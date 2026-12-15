import pytest

from atlas.config import get_settings
from atlas.tools.web import EXTRACT_DESCRIPTION, SEARCH_DESCRIPTION, get_web_tools


def test_web_tools_use_atlas_names_and_descriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    get_settings.cache_clear()

    search, extract = get_web_tools()

    assert search.name == "tavily_search"
    assert search.description == SEARCH_DESCRIPTION
    assert extract.name == "tavily_extract"
    assert extract.description == EXTRACT_DESCRIPTION
    get_settings.cache_clear()
