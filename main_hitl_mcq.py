from dotenv import load_dotenv
import os

load_dotenv()

from utils import log_message
import config
# from workflows.final_workflow_without_hallucinator import final_workflow as app
from workflows.split_path_decider import split_path_decider as app

ques = input("User: ")
# ques = "Compare the RnD activities of Apple and Google, and how do these affect the future outlook of the companies."
initial_input = {
    "question": ques,
    "max_analysts": 3,
    # "analysis_required": "no",
    "fast_vs_slow": "fast",
    "normal_vs_research": "normal",
    "image_path": "./images/image3.jpeg",
    # "image_path": "",
}  # "Compare the Research and Development expenses of Apple and Google"}


# Thread
thread = {"configurable": {"thread_id": "1"}}

# Run the graph until the first interruption
for event in app.stream(initial_input, thread, stream_mode="updates"):
    print(event)
    # print(event.get("path_decided",None))

log_message("---ASKING USER FOR CLARIFICATION---")
try:
    state = app.get_state(thread).values
    clarifying_questions = state["clarifying_questions"]
    clarifications = []

    for question in clarifying_questions:
        # log_message("CLARIFYING QUESTION:"+ str(question))
        if type(question) == str:
            user_response = input(f"{question}: ")
            clarifications.append(f"{user_response}")
        else:
            idx = list(range(1,len(question['options'])+1))
            options = '\n'.join([f"({i}) {option}" for i, option in zip(idx, question['options'])])
            user_response = input(f"{question['question']}\nOptions:\n{options}\nChoose any option: ")
            user_response = user_response.replace(" ", "").split(',')
            answers = "; ".join([question['options'][int(i)-1] for i in user_response])
            clarifications.append(f"{answers}")
    app.update_state(thread, {"clarifications": clarifications})
except:
    log_message("---NO CLARIFYING QUESTIONS---")

for event in app.stream(None, thread, stream_mode="values"):
    # print(event)
    if type(event) == dict:
        print(event.get("path_decided",None))
    else:
        print(event)

log_message("---ASKING USER FOR ANALYSIS TYPE QUERY---")
try:
    state = app.get_state(thread).values
    analysis_question = state["analysis_question"]
    if "No Analysis Required" not in analysis_question:
        user_response = input(f"{analysis_question}: ")
        app.update_state(thread, {"user_response_for_analysis": user_response})
    else:
        log_message("---NO ANALYSIS QUESTIONS---")
except:
    log_message("---NO ANALYSIS QUESTIONS---")

for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
    # print(event)
    if type(event) == dict:
        print(event.get("path_decided",None))
    else:
        print(event)


state = app.get_state(thread).values
for msg in state["messages"]:
    print(msg)
print("FINAL ANSWER:", state["final_answer"])

with open("pipeline_log.txt", "w") as file:
    pass
