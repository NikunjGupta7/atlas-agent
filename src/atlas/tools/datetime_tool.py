from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


@tool(parse_docstring=True)
def get_datetime(timezone: str = "Asia/Kolkata") -> str:
    """Get the current date, time and day of the week.

    Use this whenever the answer depends on today's date: words like "today",
    "latest", "this year", "how many days until", or before searching for news.

    Args:
        timezone: IANA timezone name, e.g. "Asia/Kolkata" or "America/New_York".
    """
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime("%A, %d %B %Y, %H:%M (%Z)")
