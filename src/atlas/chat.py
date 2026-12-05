import logging
import sys

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage

from atlas.config import get_settings
from atlas.llm import get_chat_model
from atlas.log import setup_logging
from atlas.prompts import ATLAS_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    question = " ".join(sys.argv[1:]) or "In two sentences, What is an AI agent?"
    messages = [SystemMessage(ATLAS_SYSTEM_PROMPT), HumanMessage(question)]

    model = get_chat_model()
    logger.info("Asking %s: %s", settings.chat_model, question)

    full: AIMessageChunk | None = None
    for chunk in model.stream(messages):
        print(chunk.text, end="", flush=True)
        full = chunk if full is None else full + chunk
    print()

    if full is not None and full.usage_metadata is not None:
        usage = full.usage_metadata
        logger.info(
            "Token used: input=%d output=%d total=%d",
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        )


if __name__ == "__main__":
    main()
