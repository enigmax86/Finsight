from dotenv import load_dotenv
import os

load_dotenv()
from utils import log_message
import config
from workflows._2_with_metadata_extraction import with_metadata_extraction
# from workflows.final_workflow_without_hallucinator import final_workflow as app
# from workflows._9_with_answer_grader import with_answer_grader 
# # from workflows.final_workflow import final_workflow as app
# from workflows._10_with_doc_relevance_and_answer_grader import with_doc_relevance
# from workflows._12_with_hhem_hallucination_checker import with_hhem_hallucination_checker
# from workflows._13_with_question_expansion import with_question_expansion
# from workflows._14_with_metadata_fallback import with_metadata_fallback
from workflows.contregen import final_workflow_with_contregen as app

res = with_metadata_extraction.invoke(
     
    {
        "question": "What were the net sales , profit and revenue of Google and Apple in 2022 ?"
        # "question": "What is the revenue of Apple?"
    },
    # config=config.CHAIN_DEBUG_CONFIG,
)

print(res)

# initial_input = {"question": "How does google utilize financial instruments to manage foreign currency risks across different aspects of its operations, and what specific strategies or tools are implemented to mitigate the impact of fluctuations in exchange rates?"}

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

# from workflows.generator_critic import final_workflow as app
# from workflows.final_workflow_without_hallucinator import final_workflow as app
# from workflows.final_workflow_with_path_decider import final_workflow_with_path_decider as app
# from workflows.final_workflow_with_contregen import final_workflow as app
# from workflows.contregen import final_workflow_with_contregen as app

# # Initialize the chatbot
# def chatbot():
#     log_message("Initializing Chatbot...")
    
#     # Thread for maintaining state
#     thread = {"configurable": {"thread_id": "1"}}
    
#     # Conversation loop
#     while True:
#         # Get user input
#         user_query = input("You: ")
#         if user_query.lower() in {"exit", "quit"}:
#             print("Chatbot: Goodbye!")
#             break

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

#             # Resume the workflow with clarifications
#             log_message("---RESUMING WITH CLARIFICATIONS---")
#             for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
#                 print(f"Chatbot: {event}")
#     # print(event[1]['final_answer'])

#     log_message("Chatbot session ended.")

#     # Clear pipeline logs after session
#     with open('pipeline_log.txt', 'w') as file:
#         pass


# if __name__ == "__main__":
#     chatbot()
    
