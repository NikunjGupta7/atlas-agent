from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, SystemMessage, trim_messages
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from atlas.graph.state import AgentState
from atlas.prompts import ATLAS_SYSTEM_PROMPT

MAX_CONTEXT_TOKENS = 16_000


def recent_messages(
    messages: Sequence[AnyMessage], max_tokens: int = MAX_CONTEXT_TOKENS
) -> list[BaseMessage]:
    """Keep the newest messages that fit in max_tokens, starting on a human message."""
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter="approximate",
        strategy="last",
        start_on="human",
    )


class ChatbotNode:
    """A graph node that sends the conversation to the LLM and returns its reply."""

    def __init__(self, model: BaseChatModel, tools: Sequence[BaseTool] = ()) -> None:
        self.model: Runnable[LanguageModelInput, AIMessage] = (
            model.bind_tools(tools) if tools else model
        )

    def __call__(self, state: AgentState) -> dict[str, Any]:
        system_prompt = ATLAS_SYSTEM_PROMPT
        if summary := state.get("summary"):
            system_prompt += f"\nSummary of the earlier conversation:\n{summary}\n"
        messages = [SystemMessage(system_prompt), *recent_messages(state["messages"])]
        response = self.model.invoke(messages)
        return {"messages": [response]}
