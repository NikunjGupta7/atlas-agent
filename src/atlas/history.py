import sys

from langchain_core.runnables import RunnableConfig

from atlas.config import get_settings
from atlas.graph.builder import build_graph
from atlas.memory import get_checkpointer


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: poe history <thread_id>")

    graph = build_graph(checkpointer=get_checkpointer(get_settings().checkpoint_db))
    config: RunnableConfig = {"configurable": {"thread_id": sys.argv[1]}}

    # Newest checkpoint first. Each one is the full state saved after one step.
    for snapshot in graph.get_state_history(config):
        messages = snapshot.values.get("messages", [])
        step = snapshot.metadata["step"] if snapshot.metadata else "?"
        last = messages[-1].type if messages else "-"
        print(f"step {step!s:>3} | {len(messages):>2} messages | last: {last:<6}", end="")
        print(f" | next: {snapshot.next}")


if __name__ == "__main__":
    main()
