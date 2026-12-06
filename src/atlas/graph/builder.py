from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from atlas.graph.nodes.chatbot import ChatbotNode
from atlas.graph.state import AgentState
from atlas.llm import get_chat_model


def build_graph(model: BaseChatModel | None = None) -> CompiledStateGraph[AgentState]:
    """Wire Atlas's nodes and edges together and compile the graph."""
    model = model or get_chat_model()

    builder = StateGraph(AgentState)
    builder.add_node("chatbot", ChatbotNode(model))
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)

    return builder.compile()
