from dotenv import load_dotenv

load_dotenv()

from bombay76 import config
from bombay76.workflows.naive_rag import naive_rag

res = naive_rag.invoke(
    {"question": "What is the revenue of Apple?"},
    config=config.CHAIN_DEBUG_CONFIG,
)
print("\n\n\n", res["generation"])
