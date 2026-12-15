from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from atlas.graph.nodes.chatbot import ChatbotNode
from atlas.graph.state import AgentState
from atlas.llm import get_chat_model
from atlas.tools.registry import get_tools


def build_graph(
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool] | None = None,
) -> CompiledStateGraph[AgentState]:
    """Wire Atlas's nodes and edges together and compile the graph."""
    model = model or get_chat_model()
    tools = get_tools() if tools is None else tools

    builder = StateGraph(AgentState)
    builder.add_node("chatbot", ChatbotNode(model, tools))
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")

    return builder.compile()
