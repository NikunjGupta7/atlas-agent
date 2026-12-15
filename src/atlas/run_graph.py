import sys

from langchain_core.messages import HumanMessage

from atlas.config import get_settings
from atlas.graph.builder import build_graph
from atlas.graph.state import AgentState
from atlas.log import setup_logging


def main() -> None:
    setup_logging(get_settings().log_level)
    graph = build_graph()

    question = " ".join(sys.argv[1:]) or "What day of the week will it be 100 days from today?"
    inputs: AgentState = {"messages": [HumanMessage(question)]}

    # "updates" mode yields {node_name: what_that_node_returned} after every node runs,
    # so you can watch the agent loop step by step.
    for update in graph.stream(inputs, {"recursion_limit": 12}, stream_mode="updates"):
        for node_name, node_update in update.items():
            print(f"\n========== {node_name} ==========")
            for message in node_update["messages"]:
                message.pretty_print()


if __name__ == "__main__":
    main()
