from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from atlas.graph.builder import build_graph
from atlas.graph.nodes.chatbot import ChatbotNode


def test_chatbot_node_returns_only_the_new_message() -> None:
    fake = GenericFakeChatModel(messages=iter([AIMessage("Hello from the fake model")]))
    node = ChatbotNode(fake)

    update = node({"messages": [HumanMessage("Hi")]})

    assert len(update["messages"]) == 1
    assert update["messages"][0].text == "Hello from the fake model"


def test_graph_appends_answer_to_conversation() -> None:
    fake = GenericFakeChatModel(messages=iter([AIMessage("Paris")]))
    graph = build_graph(fake, tools=[])

    result = graph.invoke({"messages": [HumanMessage("Capital of France?")]})

    assert [m.type for m in result["messages"]] == ["human", "ai"]
    assert result["messages"][-1].text == "Paris"
