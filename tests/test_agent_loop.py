from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable

from atlas.graph.builder import build_graph
from atlas.tools.calculator import calculator


class FakeToolCallingModel(GenericFakeChatModel):
    """A fake LLM that accepts tools. The real ChatOpenAI would send them to the API."""

    def bind_tools(
        self, tools: Sequence[Any], **kwargs: Any
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self


def ask_calculator(expression: str) -> AIMessage:
    """What the model returns when it decides to call the calculator."""
    tool_call = {"name": "calculator", "args": {"expression": expression}, "id": "call_1"}
    return AIMessage(content="", tool_calls=[tool_call])


def test_agent_calls_a_tool_then_answers() -> None:
    fake = FakeToolCallingModel(messages=iter([ask_calculator("6 * 7"), AIMessage("It is 42.")]))
    graph = build_graph(fake, tools=[calculator])

    result = graph.invoke({"messages": [HumanMessage("What is 6 times 7?")]})

    messages = result["messages"]
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
    assert messages[2].content == "42"
    assert messages[-1].text == "It is 42."


def test_tool_error_is_sent_back_to_the_model() -> None:
    fake = FakeToolCallingModel(
        messages=iter([ask_calculator("x + 1"), AIMessage("I can only do plain numbers.")])
    )
    graph = build_graph(fake, tools=[calculator])

    result = graph.invoke({"messages": [HumanMessage("What is x + 1?")]})

    tool_message = result["messages"][2]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.status == "error"
    assert result["messages"][-1].text == "I can only do plain numbers."
