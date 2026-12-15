from langchain_core.tools import BaseTool
from langchain_tavily import TavilyExtract, TavilySearch

from atlas.config import get_settings

SEARCH_DESCRIPTION = (
    "Search the web for current or factual information. Returns the top results, each "
    "with a title, URL and a content snippet. Use it for news, recent events, prices, "
    "releases, or anything that may have changed after your training data. "
    "Write the query as a short search phrase, not a full question."
)

EXTRACT_DESCRIPTION = (
    "Read the full text of one or more web pages. Use it after tavily_search when a "
    "snippet is not enough and you need the details from a specific URL."
)


def get_web_tools() -> list[BaseTool]:
    """Build the Tavily search and extract tools with Atlas's settings."""
    api_key = get_settings().tavily_api_key.get_secret_value()
    search = TavilySearch(
        tavily_api_key=api_key,
        description=SEARCH_DESCRIPTION,
        max_results=5,
        search_depth="basic",
    )
    extract = TavilyExtract(
        tavily_api_key=api_key,
        description=EXTRACT_DESCRIPTION,
        extract_depth="basic",
    )
    return [search, extract]
