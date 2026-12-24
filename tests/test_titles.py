from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult

from atlas.titles import clean_title, fallback_title, make_title


class BrokenModel(GenericFakeChatModel):
    """A fake LLM whose API call always fails, like a network error."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        raise ConnectionError("API is down")


def fake_model(reply: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(reply)]))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Japan Trip Planning", "Japan Trip Planning"),
        ('"Japan Trip Planning."', "Japan Trip Planning"),
        ("  Japan Trip Planning\nHope this helps!", "Japan Trip Planning"),
        ("", ""),
    ],
)
def test_clean_title(raw: str, expected: str) -> None:
    assert clean_title(raw) == expected


def test_fallback_title_shortens_long_questions() -> None:
    assert fallback_title("Plan a trip") == "Plan a trip"
    assert fallback_title("x" * 100) == "x" * 40 + "..."
    assert fallback_title("   ") == "New chat"


def test_make_title_uses_the_models_reply() -> None:
    model = fake_model('"April Japan Trip Planning."')

    title = make_title(model, "Plan a trip to Japan in April", "Here is a plan...")

    assert title == "April Japan Trip Planning"


def test_make_title_falls_back_when_the_model_fails() -> None:
    model = BrokenModel(messages=iter([]))

    assert make_title(model, "Plan a trip to Japan", "...") == "Plan a trip to Japan"


def test_make_title_falls_back_when_the_reply_is_empty() -> None:
    assert make_title(fake_model("   "), "Plan a trip to Japan", "...") == "Plan a trip to Japan"
