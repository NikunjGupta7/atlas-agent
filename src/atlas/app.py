import logging
import uuid
from typing import Literal

import streamlit as st
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from streamlit.delta_generator import DeltaGenerator

from atlas.config import get_settings
from atlas.conversations import NEW_CHAT_TITLE, ChatMessage, ConversationStore, ToolUse
from atlas.graph.builder import build_graph
from atlas.graph.state import AgentState
from atlas.llm import get_chat_model
from atlas.memory import get_checkpointer
from atlas.titles import make_title

logger = logging.getLogger(__name__)

type ButtonType = Literal["primary", "secondary"]

TOOL_PREVIEW_CHARS = 1_000  # keep at most this much of a tool's raw output


# ---------- shared resources: built once per server process ----------


@st.cache_resource
def get_graph() -> CompiledStateGraph[AgentState]:
    """The agent, with its own memory (the checkpointer)."""
    return build_graph(checkpointer=get_checkpointer(get_settings().checkpoint_db))


@st.cache_resource
def get_store() -> ConversationStore:
    """The full conversation record that the UI shows."""
    return ConversationStore(get_settings().checkpoint_db)


@st.cache_resource
def get_title_model() -> BaseChatModel:
    """A plain model (no tools) for naming threads."""
    return get_chat_model()


# ---------- which conversation is open ----------


def config_for(thread_id: str) -> RunnableConfig:
    """Settings for one graph run: memory (thread_id), a step limit, and trace labels."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
        "run_name": "Atlas turn",
        "tags": ["ui"],
        "metadata": {"thread_id": thread_id},
    }


def title_config(thread_id: str) -> RunnableConfig:
    """Trace labels for the title call, so its trace joins the same thread in LangSmith."""
    return {"run_name": "Title", "tags": ["ui", "title"], "metadata": {"thread_id": thread_id}}


def current_thread_id() -> str:
    """The thread in the URL (?thread=...); a bare URL starts a new chat."""
    thread_id = st.query_params.get("thread")
    if not thread_id:
        thread_id = uuid.uuid4().hex[:8]
        st.query_params["thread"] = thread_id
    return thread_id


def open_thread(thread_id: str | None) -> None:
    """Switch to another conversation; None means a brand-new chat."""
    if thread_id:
        st.query_params["thread"] = thread_id
    else:
        st.query_params.clear()
    st.rerun()


# ---------- drawing ----------


def show_sidebar(store: ConversationStore, current: str) -> None:
    """New-chat button plus one button per saved conversation; the open one is highlighted."""
    with st.sidebar:
        st.header("Conversations")
        if st.button("New chat", icon=":material/add:", width="stretch"):
            open_thread(None)
        for thread in store.list_threads():
            kind: ButtonType = "primary" if thread.thread_id == current else "secondary"
            if st.button(thread.title, key=thread.thread_id, type=kind, width="stretch"):
                open_thread(thread.thread_id)


def tools_label(tools: list[ToolUse]) -> str:
    """The title of the collapsible tool box, e.g. "Used 2 tools: calculator, get_datetime"."""
    count = "1 tool" if len(tools) == 1 else f"{len(tools)} tools"
    return f"🔧 Used {count}: {', '.join(tool.name for tool in tools)}"


def show_tool(box: DeltaGenerator, tool: ToolUse) -> None:
    """Write one tool call (what was asked) and its result (what came back) into a box."""
    box.markdown(f"**{tool.name}** `{tool.args}`")
    box.code(tool.result, language=None, wrap_lines=True)


def show_history(messages: list[ChatMessage]) -> None:
    """Redraw the saved conversation from the conversation store."""
    for message in messages:
        with st.chat_message(message.role):
            if message.tools:
                box = st.status(tools_label(message.tools), state="complete")
                for tool in message.tools:
                    show_tool(box, tool)
            st.markdown(message.content)


def stream_reply(
    graph: CompiledStateGraph[AgentState], question: str, config: RunnableConfig
) -> ChatMessage | None:
    """Run the graph and draw its reply live. Returns the reply, or None if the graph failed."""
    status_slot = st.empty()  # a placeholder we can clear later
    activity = status_slot.status("Thinking...")
    answer_slot = st.empty()

    answer = ""
    calls: dict[str | None, ToolCall] = {}
    tools: list[ToolUse] = []

    inputs: AgentState = {"messages": [HumanMessage(question)]}
    parts = graph.stream(inputs, config, stream_mode=["messages", "updates"], version="v2")
    try:
        for part in parts:
            if part["type"] == "messages":
                # One token (a small piece of text) from an LLM call inside some node.
                chunk, metadata = part["data"]
                if metadata.get("langgraph_node") == "chatbot" and isinstance(chunk, AIMessage):
                    answer += chunk.text
                    answer_slot.markdown(answer + "▌")
            elif part["type"] == "updates":
                # A node has finished; data is {node_name: what_it_returned}.
                for node_update in part["data"].values():
                    for message in (node_update or {}).get("messages", []):
                        if isinstance(message, AIMessage):
                            for call in message.tool_calls:
                                calls[call["id"]] = call
                                activity.update(label=f"🔧 Running {call['name']}...")
                        elif isinstance(message, ToolMessage):
                            asked = calls.get(message.tool_call_id)
                            tool = ToolUse(
                                name=message.name or "tool",
                                args=asked["args"] if asked else {},
                                result=message.text[:TOOL_PREVIEW_CHARS],
                            )
                            tools.append(tool)
                            show_tool(activity, tool)
    except Exception:
        logger.exception("The graph failed while answering")
        status_slot.empty()  # stop the "Thinking..." spinner
        answer_slot.error("Sorry, something went wrong while answering. Please try again.")
        return None

    answer_slot.markdown(answer)
    if tools:
        activity.update(label=tools_label(tools), state="complete")
    else:
        status_slot.empty()  # no tools were needed: remove the "Thinking..." box
    return ChatMessage("assistant", answer, tools)


# ---------- the page ----------


def main() -> None:
    st.set_page_config(page_title="Atlas", page_icon="🧭")
    st.title("🧭 Atlas")
    st.caption("A research assistant that can search the web, calculate and tell the time.")

    graph, store = get_graph(), get_store()
    thread_id = current_thread_id()
    show_sidebar(store, thread_id)
    show_history(store.messages(thread_id))

    if question := st.chat_input("Ask Atlas anything"):
        store.add_message(thread_id, ChatMessage("user", question))
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            reply = stream_reply(graph, question, config_for(thread_id))
        if reply is None:
            return  # keep the error on screen; the question is saved, so the user can retry
        store.add_message(thread_id, reply)

        if store.title(thread_id) == NEW_CHAT_TITLE:
            title = make_title(get_title_model(), question, reply.content, title_config(thread_id))
            store.set_title(thread_id, title)
        st.rerun()  # redraw from the store so the sidebar and history are up to date


main()
