from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from atlas.graph.builder import build_graph
from atlas.graph.state import AgentState


def make_graph(*replies: str) -> CompiledStateGraph[AgentState]:
    """A graph with memory, whose fake model gives these replies in order."""
    fake = GenericFakeChatModel(messages=iter([AIMessage(reply) for reply in replies]))
    return build_graph(fake, tools=[], checkpointer=InMemorySaver())


def test_same_thread_remembers_earlier_messages() -> None:
    graph = make_graph("Nice to meet you, Asha.", "Your name is Asha.")
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

    graph.invoke({"messages": [HumanMessage("Hi, I'm Asha")]}, config)
    result = graph.invoke({"messages": [HumanMessage("What is my name?")]}, config)

    assert [m.type for m in result["messages"]] == ["human", "ai", "human", "ai"]


def test_different_threads_are_separate() -> None:
    graph = make_graph("Hello!", "Hi there!")

    graph.invoke({"messages": [HumanMessage("Hi")]}, {"configurable": {"thread_id": "a"}})
    result = graph.invoke({"messages": [HumanMessage("Hi")]}, {"configurable": {"thread_id": "b"}})

    assert len(result["messages"]) == 2
