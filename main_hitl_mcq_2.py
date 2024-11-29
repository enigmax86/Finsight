from dotenv import load_dotenv
import os

load_dotenv()
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = "https://api.smith.langchain.com"
os.environ['LANGCHAIN_API_KEY'] = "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" #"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"
os.environ['LANGCHAIN_PROJECT'] = "pathway-testing-04"

from utils import log_message
import config
from workflows.final_workflow import final_workflow as app

ques = input("User: ") #"In what aspects is Apple ahead of Google?"#"Compare the RnD activities of Apple and Google, and how do these affect the future outlook of the companies."
initial_input = {
    "question": ques,
    "max_analysts": 3,
    "analysis_required": True,
    "num_cq": 0
}  # "Compare the Research and Development expenses of Apple and Google"}

# Thread
thread = {"configurable": {"thread_id": "1"}}

# Run the graph until the first interruption
for event in app.stream(initial_input, thread, stream_mode="values"):
    #print(event)
    pass

hitl = True
while hitl:
    log_message("---ASKING USER FOR CLARIFICATION---")
    try:
        state = app.get_state(thread).values
        clarifying_questions = state["clarifying_questions"]
        clarifications = []

        question = clarifying_questions[-1]
        # log_message("CLARIFYING QUESTION:"+ str(question))
        if question == "DONE":
            break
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
        #if(state['analysis_required']):
        #    analysis_suggestions = state['analysis_suggestions']
        #    print("What type of Analysis would you like to perform:")
        #    user_response = input(f"{analysis_suggestions}: ")
        #    app.update_state(thread, {"analysis_type": user_response})
    except:
        log_message("---NO CLARIFYING QUESTIONS---")

    for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
        #if event[1]['num_cq'] >= 3:
        #    hitl = False
        #    break
        pass

for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
    print(event)

state = app.get_state(thread).values
print("FINAL ANSWER:", state["final_answer"])

with open("pipeline_log.txt", "w") as file:
    pass

