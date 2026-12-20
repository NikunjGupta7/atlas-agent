from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, RemoveMessage

from atlas.graph.state import AgentState

SUMMARIZE_AFTER = 20  # summarise once the thread holds more messages than this
KEEP_RECENT_TURNS = 2  # the last N user turns are always kept word for word

SUMMARY_PROMPT = """Update the running summary of a conversation between a user and Atlas,
a research assistant. Keep facts about the user (name, goals, preferences), decisions made
and open questions. Drop small talk and raw tool output. Write at most 150 words.

Current summary:
{summary}

New messages to fold into the summary:
{transcript}
"""


def needs_summary(state: AgentState) -> bool:
    """True when the thread has grown long enough to be worth summarising."""
    return len(state["messages"]) > SUMMARIZE_AFTER


def split_index(messages: Sequence[AnyMessage], keep_turns: int) -> int:
    """Where the kept part starts: at the keep_turns-th user message from the end."""
    human_indexes = [i for i, message in enumerate(messages) if message.type == "human"]
    if len(human_indexes) <= keep_turns:
        return 0
    return human_indexes[-keep_turns]


class SummarizeNode:
    """Folds old messages into state["summary"] and removes them from state["messages"]."""

    def __init__(self, model: BaseChatModel, keep_turns: int = KEEP_RECENT_TURNS) -> None:
        self.model = model
        self.keep_turns = keep_turns

    def __call__(self, state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        old = messages[: split_index(messages, self.keep_turns)]
        if not old:
            return {}

        transcript = "\n".join(f"{message.type}: {message.text[:500]}" for message in old)
        prompt = SUMMARY_PROMPT.format(
            summary=state.get("summary") or "(none yet)", transcript=transcript
        )
        response = self.model.invoke([HumanMessage(prompt)])

        return {
            "summary": response.text,
            "messages": [RemoveMessage(id=message.id) for message in old if message.id],
        }
