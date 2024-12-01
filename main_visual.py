from dotenv import load_dotenv
import os

load_dotenv()
from utils import log_message
import config
# from workflows.series_parallel import final_workflow as app
from workflows.post_processing import visual_workflow as visual_workflow_app
from workflows.rag_e2e import rag_e2e as app

####### Debugging ####

# initial_input = {
#     # "question": "In the 2023 financial reports of Alphabet Inc., the parent company of Google, what specific factors led to the growth in Google Services' operating income and what percentage did Google Cloud revenues increase by during the same year? Please provide insights into the overall financial performance and strategic developments that drove these results, as outlined in the company's 10-K documents for the year 2023."
#     # "question": "How does google utilize financial instruments to manage foreign currency risks across different aspects of its operations, and what specific strategies or tools are implemented to mitigate the impact of fluctuations in exchange rates?"
#     # "question": "What was the Total Demand creation expense for NIKE for year ending May 31, 2023"
#     # "question": "How many employees did apple have globally as of June 30, 2023?"
#     "question": "What was the effective tax rate for Apple in 2023?"
#     # "question": "What were some significant announcements made by Apple in the first quarter of 2023?"
#     # "question": "What are the key software-enabled services General Motors(GM)  offers in its vehicles in 2023?"
#     # "question": "What were Apple's total employee count and why it is small?"
# }

# res = app.invoke(initial_input)
# answer = {"input_data":res['answer']}

answer = {"input_data":"The revenue of apple is 10k usd and for google it is 20k usd for 2023 and profit of apple is 1k usd and google is 2k usd"}
vis = visual_workflow_app.invoke(answer)
print(vis.get("charts", []))
# print(vis.get("final_chart_names", []))  
# print(vis.get("final_insights", []))     
# print(vis.get("final_output", []))
# print(res['answer'])

exit(0)






initial_input = {
    "question": "Compare the Research and Development expenses of Apple and Google and give some figures in your answer too."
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
    try:
        if event[1]["final_answer"]:
            print(event)
            final_response = event[1]["final_answer"]
            break
    except:
        print(event)

if final_response == "":
    print("No final answer found")
    exit()

thread = {"configurable": {"thread_id": "2"}}
# insights = []
# final_answer_charts = ''
visual_input = {"input_data": final_response}
for event in visual_workflow_app.stream(visual_input, thread, stream_mode="values"):
    print(event)
