import sys
import uuid

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from atlas.config import get_settings
from atlas.graph.builder import build_graph
from atlas.graph.state import AgentState
from atlas.log import setup_logging
from atlas.memory import get_checkpointer

EXIT_WORDS = {"exit", "quit", "bye"}


def print_messages(messages: list[AnyMessage]) -> None:
    """Show tool activity briefly and the final answer in full."""
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print(f"    -> Calling {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            print(f"    <- {message.name} returned {len(message.text)} characters")
        elif isinstance(message, AIMessage):
            print(f"\nAtlas: {message.text}")


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    graph = build_graph(checkpointer=get_checkpointer(settings.checkpoint_db))
    thread_id = sys.argv[1] if len(sys.argv) > 1 else uuid.uuid4().hex[:8]
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
        "run_name": "Atlas turn",
        "tags": ["cli"],
        "metadata": {"thread_id": thread_id},
    }
    saved = graph.get_state(config).values.get("messages", [])
    print(f"Atlas (thread {thread_id}, {len(saved)} saved messages). Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            break

        inputs: AgentState = {"messages": [HumanMessage(question)]}
        for update in graph.stream(inputs, config, stream_mode="updates"):
            for node_update in update.values():
                if not node_update:
                    continue
                if "summary" in node_update:
                    print("  (memory: older messages folded into the summary)")
                print_messages(node_update.get("messages", []))


if __name__ == "__main__":
    main()
