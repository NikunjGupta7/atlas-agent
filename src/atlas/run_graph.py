import logging
import sys

from langchain_core.messages import AIMessageChunk, HumanMessage

from atlas.config import get_settings
from atlas.graph.builder import build_graph
from atlas.graph.state import AgentState
from atlas.log import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging(get_settings().log_level)
    graph = build_graph()

    question = " ".join(sys.argv[1:]) or "In two sentences, what is LangGraph?"
    inputs: AgentState = {"messages": [HumanMessage(question)]}

    # 1. invoke: run the whole graph, get the final state back.
    final_state = graph.invoke(inputs)
    logger.info("invoke returned %d messages", len(final_state["messages"]))
    for message in final_state["messages"]:
        logger.info("  %s: %s", message.type, message.text[:60])

    # 2. stream: watch the answer token by token as the node produces it.
    print("\n--- streaming ---")
    for chunk, _metadata in graph.stream(inputs, stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk):
            print(chunk.text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
