from dotenv import load_dotenv

load_dotenv()

from bombay76 import config
from bombay76.workflows.with_question_decomposition import with_question_decomposition

res = with_question_decomposition.invoke(
    {
        "question": "Compare the revenue of Apple and Google."
        # "question": "What is the revenue of Apple?"
    },
    # config=config.CHAIN_DEBUG_CONFIG,
)
print("\n\n\nFinal Answer:", res["answer"])
