from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from atlas.graph.builder import build_graph
from atlas.graph.nodes.chatbot import recent_messages


def test_recent_messages_keeps_the_newest_and_starts_with_a_question() -> None:
    messages: list[AnyMessage] = []
    for _ in range(50):
        messages += [HumanMessage("question " * 50), AIMessage("answer " * 50)]

    kept = recent_messages(messages, max_tokens=1_000)

    assert 0 < len(kept) < len(messages)
    assert kept[0].type == "human"
    assert kept[-1] is messages[-1]


def test_long_conversation_is_summarised() -> None:
    history: list[AnyMessage] = []
    for i in range(10):
        history += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    fake = GenericFakeChatModel(
        messages=iter([AIMessage("a10"), AIMessage("The user asked ten questions.")])
    )
    graph = build_graph(fake, tools=[])

    result = graph.invoke({"messages": [*history, HumanMessage("q10")]})

    assert result["summary"] == "The user asked ten questions."
    assert [m.text for m in result["messages"]] == ["q9", "a9", "q10", "a10"]


def test_short_conversation_is_not_summarised() -> None:
    fake = GenericFakeChatModel(messages=iter([AIMessage("Hello!")]))
    graph = build_graph(fake, tools=[])

    result = graph.invoke({"messages": [HumanMessage("Hi")]})

    assert "summary" not in result
    assert len(result["messages"]) == 2
