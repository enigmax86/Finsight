from dotenv import load_dotenv
import os

load_dotenv()

from utils import log_message


from workflows.rag_e2e import rag_e2e as app


initial_input = {
    "question": "How does google utilize financial instruments to manage foreign currency risks across different aspects of its operations, and what specific strategies or tools are implemented to mitigate the impact of fluctuations in exchange rates?"
}

res = app.invoke(initial_input)

print(res['answer'])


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


# # Initialize the chatbot
# def chatbot():
#     log_message("Initializing Chatbot...")
#     with open("pipeline_log.txt", "w") as file:
#         pass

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

# #     log_message("Chatbot session ended.")


# if __name__ == "__main__":
#     chatbot()
