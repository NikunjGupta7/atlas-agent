from langchain_openai import ChatOpenAI

from atlas.config import get_settings


def get_chat_model() -> ChatOpenAI:
    """Build the chat model from settings, Every part of Atlas gets its LLM from here."""

    settings = get_settings()

    return ChatOpenAI(
        model_name=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        use_responses_api=True,
        stream_usage=True,
        request_timeout=60,
        max_retries=2,
    )
