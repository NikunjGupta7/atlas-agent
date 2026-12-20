from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from atlas.graph.nodes.chatbot import ChatbotNode
from atlas.graph.nodes.summarize import SummarizeNode, needs_summary
from atlas.graph.state import AgentState
from atlas.llm import get_chat_model
from atlas.tools.registry import get_tools


def route_after_chatbot(state: AgentState) -> Literal["tools", "summarize", "__end__"]:
    """Run requested tools; otherwise tidy up memory if it has grown; otherwise stop."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    if needs_summary(state):
        return "summarize"
    return "__end__"


def build_graph(
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraph[AgentState]:
    """Wire Atlas's nodes and edges together and compile the graph."""
    model = model or get_chat_model()
    tools = get_tools() if tools is None else tools

    builder = StateGraph(AgentState)
    builder.add_node("chatbot", ChatbotNode(model, tools))
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_node("summarize", SummarizeNode(model))

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", route_after_chatbot)
    builder.add_edge("tools", "chatbot")
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer)
