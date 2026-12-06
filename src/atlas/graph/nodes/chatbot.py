from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from atlas.graph.state import AgentState
from atlas.prompts import ATLAS_SYSTEM_PROMPT


class ChatbotNode:
    """A graph node that sends the conversation to the LLM and returns its reply."""

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    def __call__(self, state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(ATLAS_SYSTEM_PROMPT), *state["messages"]]
        response = self.model.invoke(messages)
        return {"messages": [response]}
