from dotenv import load_dotenv

load_dotenv()

from bombay76 import config
from bombay76.workflows.with_question_decomposition_v2 import (
    with_question_decomposition_v2,
)

res = with_question_decomposition_v2.invoke(
    {
        # "question": "Compare the revenue made by Youtube between the years 2021 to 2023."
        # "question": "What is the revenue of Apple?"
        # "question": "What are the total assets held by Google at the end of the half-yearly period H1 2023? Extract the total assets held by Google at the end of the half-yearly period H1 2023. Include all categories such as cash, investments, loans, and other financial instruments."
        "question": "What is the total revenue of Google? How is it divided among its different services such as search, youtube, etc.?"
        # "question": "What is the revenue of Apple?"
    },
    # config=config.CHAIN_DEBUG_CONFIG,
)





print("\n\n\nFinal Answer:", res["answer"])
