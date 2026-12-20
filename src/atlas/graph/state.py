from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Everything that flows between Atlas's nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    summary: NotRequired[str]
