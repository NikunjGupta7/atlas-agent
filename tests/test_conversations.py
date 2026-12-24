from pathlib import Path

from atlas.conversations import (
    NEW_CHAT_TITLE,
    ChatMessage,
    ConversationStore,
    Thread,
    ToolUse,
)


def test_a_new_store_is_empty(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "atlas.sqlite")

    assert store.list_threads() == []
    assert store.messages("missing") == []
    assert store.title("missing") is None
    store.close()


def test_messages_come_back_in_order_with_their_tools(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "atlas.sqlite")
    tool = ToolUse(name="calculator", args={"expression": "2450 * 0.18"}, result="441")

    store.add_message("t1", ChatMessage("user", "What is 18% of 2450?"))
    store.add_message("t1", ChatMessage("assistant", "It is 441.", [tool]))

    assert store.messages("t1") == [
        ChatMessage("user", "What is 18% of 2450?"),
        ChatMessage("assistant", "It is 441.", [tool]),
    ]
    store.close()


def test_threads_are_listed_most_recently_active_first(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "atlas.sqlite")

    store.add_message("first", ChatMessage("user", "hi"))
    store.add_message("second", ChatMessage("user", "hello"))
    store.add_message("first", ChatMessage("user", "me again"))  # "first" is active again

    assert store.list_threads() == [
        Thread("first", NEW_CHAT_TITLE),
        Thread("second", NEW_CHAT_TITLE),
    ]
    assert store.list_threads(limit=1) == [Thread("first", NEW_CHAT_TITLE)]
    store.close()


def test_a_title_can_be_set(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "atlas.sqlite")
    store.add_message("t1", ChatMessage("user", "Plan a trip to Japan"))

    assert store.title("t1") == NEW_CHAT_TITLE
    store.set_title("t1", "Japan Trip Planning")

    assert store.title("t1") == "Japan Trip Planning"
    store.close()


def test_conversations_survive_a_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "atlas.sqlite"
    first = ConversationStore(db_path)
    first.add_message("t1", ChatMessage("user", "Remember me"))
    first.close()

    second = ConversationStore(db_path)

    assert second.messages("t1") == [ChatMessage("user", "Remember me")]
    second.close()
