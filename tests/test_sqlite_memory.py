from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from atlas.graph.builder import build_graph
from atlas.memory import get_checkpointer


def test_conversation_survives_a_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "atlas.sqlite"
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

    # First "run" of the program.
    first_saver = get_checkpointer(db_path)
    first = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage("Hi Asha!")])),
        tools=[],
        checkpointer=first_saver,
    )
    first.invoke({"messages": [HumanMessage("I'm Asha")]}, config)
    first_saver.conn.close()

    # Second "run": brand-new graph and connection, same file on disk.
    second_saver = get_checkpointer(db_path)
    second = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage("You are Asha.")])),
        tools=[],
        checkpointer=second_saver,
    )
    result = second.invoke({"messages": [HumanMessage("Who am I?")]}, config)
    second_saver.conn.close()

    assert [m.type for m in result["messages"]] == ["human", "ai", "human", "ai"]
