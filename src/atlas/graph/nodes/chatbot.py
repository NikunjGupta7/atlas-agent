from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from atlas.graph.state import AgentState
from atlas.prompts import ATLAS_SYSTEM_PROMPT


class ChatbotNode:
    """A graph node that sends the conversation to the LLM and returns its reply."""

    def __init__(self, model: BaseChatModel, tools: Sequence[BaseTool] = ()) -> None:
        self.model: Runnable[LanguageModelInput, AIMessage] = (
            model.bind_tools(tools) if tools else model
        )

    def __call__(self, state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(ATLAS_SYSTEM_PROMPT), *state["messages"]]
        response = self.model.invoke(messages)
        return {"messages": [response]}
