import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

logger = logging.getLogger(__name__)

TITLE_PROMPT = """You name conversations for a chat sidebar.
Write a title of 3 to 6 words for the conversation you are given.
Reply with the title only: no quotes and no full stop at the end."""

MAX_TITLE_CHARS = 60  # a safety cap in case the model ignores "3 to 6 words"
FALLBACK_CHARS = 40  # how much of the question to use when no title can be made
EXCERPT_CHARS = 500  # the title only needs the start of the conversation


def fallback_title(question: str) -> str:
    """The start of the first question, used when the model can't give a title."""
    first_line = question.strip().splitlines()[0] if question.strip() else "New chat"
    if len(first_line) <= FALLBACK_CHARS:
        return first_line
    return first_line[:FALLBACK_CHARS].rstrip() + "..."


def clean_title(raw: str) -> str:
    """Tidy what the model wrote: first line only, no quotes, no full stop, not too long."""
    lines = raw.strip().splitlines()
    title = lines[0].strip().strip("\"'`").rstrip(".").strip() if lines else ""
    return title[:MAX_TITLE_CHARS]


def make_title(
    model: BaseChatModel, question: str, answer: str, config: RunnableConfig | None = None
) -> str:
    """Ask the model for a short title; never fail, because a title is only cosmetic."""
    conversation = f"User: {question[:EXCERPT_CHARS]}\nAssistant: {answer[:EXCERPT_CHARS]}"
    try:
        response = model.invoke([SystemMessage(TITLE_PROMPT), HumanMessage(conversation)], config)
    except Exception:
        logger.warning("Could not generate a title; using the question instead", exc_info=True)
        return fallback_title(question)
    return clean_title(response.text) or fallback_title(question)
