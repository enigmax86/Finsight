from dotenv import load_dotenv
import os

load_dotenv()
from utils import log_message
import config

from workflows.final_workflow_without_hallucinator import final_workflow as app
#from workflows.final_workflow_with_contregen import final_workflow as app


initial_input = {
    "question": "Compare the Research and Development expenses of Apple and Google"
}

# Thread
thread = {"configurable": {"thread_id": "1"}}

# Run the graph until the first interruption
for event in app.stream(initial_input, thread, stream_mode="values"):
    print(event)
log_message("---ASKING USER FOR CLARIFICATION---")
state = app.get_state(thread).values
clarifying_questions = state["clarifying_questions"]
clarifications = []

for question in clarifying_questions:
    # log_message("CLARIFYING QUESTION:"+ str(question))
    user_response = input(f"{question}: ")
    clarifications.append(f"{question}: {user_response}")
app.update_state(thread, {"clarifications": clarifications})
for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
    print(event)

with open("pipeline_log.txt", "w") as file:
    pass
