from dotenv import load_dotenv
import os

load_dotenv()
import json
import uuid
from utils import log_message
from datetime import datetime
import config
from langchain_core.messages import HumanMessage, AIMessage
# from workflows.final_workflow_without_hallucinator import final_workflow as app
# from workflows._9_with_answer_grader import with_answer_grader 
# # from workflows.final_workflow import final_workflow as app
# from workflows._10_with_doc_relevance_and_answer_grader import with_doc_relevance
# from workflows._12_with_hhem_hallucination_checker import with_hhem_hallucination_checker
# from workflows._13_with_question_expansion import with_question_expansion
# from workflows._14_with_metadata_fallback import with_metadata_fallback
from workflows.contregen_v2 import final_workflow_with_contregen_v2 as app

initial_input = {"question": "How does google utilize financial instruments to manage foreign currency risks across different aspects of its operations, and what specific strategies or tools are implemented to mitigate the impact of fluctuations in exchange rates?"}

# thread = {"configurable": {"thread_id": "1"}}

# # # Run the graph until the first interruption
# for event in app.stream(initial_input, thread, stream_mode="values"):
#     print(event)
# log_message("---ASKING USER FOR CLARIFICATION---")
# state=app.get_state(thread).values
# clarifying_questions=state["clarifying_questions"]
# clarifications = []

# for question in clarifying_questions:
#     # log_message("CLARIFYING QUESTION:"+ str(question))
#     user_response = input(f"{question}: ")
#     clarifications.append(f"{question}: {user_response}")
# app.update_state(
#     thread,
#     {"clarifications":clarifications}
# )
# for event in app.stream(None, thread, stream_mode="values",subgraphs=True):
#     print(event)
#     # print(event[1]['final_answer'])


#########  ------------- Conversation Chatbot

# Initialize the chatbot
def chatbot():
    log_message("Initializing Chatbot...")
    folder_path = 'logs'
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
    
    # Thread for maintaining state
    thread = {"configurable": {"thread_id": "1"}}
    
    # Conversation loop
    while True:
        # Get user input
        user_query = input("You: ")
        if user_query.lower() in {"exit", "quit"}:
            print("Chatbot: Goodbye!")
            break

#         # Input to the workflow
#         input_data = {"question": user_query}

#         # Run the workflow
#         log_message("---PROCESSING QUERY---")
#         for event in app.stream(input_data, thread, stream_mode="values"):
#             print(f"Chatbot: {event}")

#         # Check for clarifying questions
#         state = app.get_state(thread).values
#         clarifying_questions = state.get("clarifying_questions", [])
#         clarifications = []

#         if clarifying_questions:
#             log_message("---ASKING USER FOR CLARIFICATIONS---")
#             for question in clarifying_questions:
#                 user_response = input(f"Chatbot (Clarification needed): {question}: ")
#                 clarifications.append(f"{question}: {user_response}")

#             # Update state with clarifications
#             app.update_state(thread, {"clarifications": clarifications})

            # Resume the workflow with clarifications
            log_message("---RESUMING WITH CLARIFICATIONS---")
            for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
                print(f"Chatbot: {event}")
            state=app.get_state(thread).values
            question=state.get("question","")
            final_answer=state.get("final_answer","")
            data={
                "time_stamp": datetime.now().isoformat() ,
                "User":HumanMessage(content=question,role="User"),
                "Chatbot":AIMessage(content=final_answer,role="Chatbot")
            }
            conversation_id=str(uuid.uuid4())

            with open(f"conversational_history/{conversation_id}.json", "w") as file:
                json.dump(data, file, indent=4)

# #     log_message("Chatbot session ended.")


# if __name__ == "__main__":
#     chatbot()
