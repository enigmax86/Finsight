from dotenv import load_dotenv

load_dotenv()

from bombay76 import config
from bombay76.workflows.crag_with_HITL import crag_with_HITL

initial_input = {"question": "What is the revenue of Apple?"}

# Thread
thread = {"configurable": {"thread_id": "1"}}

# Run the graph until the first interruption
for event in crag_with_HITL.stream(initial_input, thread, stream_mode="values"):
    print(event)
print("---ASKING USER FOR CLARIFICATION---")
state=crag_with_HITL.get_state(thread).values
clarifying_questions=state["clarifying_questions"]
clarifications = []

for question in clarifying_questions:
    print("CLARIFYING QUESTION:", question)
    user_response = input(f"{question}: ")
    clarifications.append(f"{question}: {user_response}")
crag_with_HITL.update_state(
    thread,
    {"clarifications":clarifications}
)
for event in crag_with_HITL.stream(None, thread, stream_mode="values",subgraphs=True):
    print(event)
