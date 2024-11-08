from dotenv import load_dotenv

load_dotenv()

from bombay76 import config
from bombay76.workflows.crag_with_HITL import crag_with_HITL
from bombay76.workflows.with_question_decomposition_v2 import with_question_decomposition_v2
from bombay76.workflows._11_with_metadata_filtering import with_metadata_filtering

# initial_input = {"question": "What is the revenue of Apple?"}

res = with_metadata_filtering.invoke(
    {
        "question": "What is the revenue of google for 2021 ?"
    },
    # config=config.CHAIN_DEBUG_CONFIG,
)
print(res["answer"])

# res = with_question_decomposition_v2.invoke(
#     {
#         "question": "What is the revenue of Apple and Google for 2021 and 2022 ?"
#     },
#     # config=config.CHAIN_DEBUG_CONFIG,
# )
# print(res["answer"])


# # Thread
# thread = {"configurable": {"thread_id": "1"}}

# # Run the graph until the first interruption
# for event in crag_with_HITL.stream(initial_input, thread, stream_mode="values"):
#     print(event)
# print("---ASKING USER FOR CLARIFICATION---")
# state=crag_with_HITL.get_state(thread).values
# clarifying_questions=state["clarifying_questions"]
# clarifications = []

# for question in clarifying_questions:
#     print("CLARIFYING QUESTION:", question)
#     user_response = input(f"{question}: ")
#     clarifications.append(f"{question}: {user_response}")
# crag_with_HITL.update_state(
#     thread,
#     {"clarifications":clarifications}
# )
# for event in crag_with_HITL.stream(None, thread, stream_mode="values",subgraphs=True):
#     print(event)
