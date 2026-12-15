from langchain_core.tools import BaseTool

from atlas.tools.calculator import calculator
from atlas.tools.datetime_tool import get_datetime
from atlas.tools.web import get_web_tools


def get_tools() -> list[BaseTool]:
    """Every tool Atlas can use. This is the one place to add or remove a tool."""
    return [get_datetime, calculator, *get_web_tools()]
