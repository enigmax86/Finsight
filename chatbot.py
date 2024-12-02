from dotenv import load_dotenv
import os
import json
import uuid
from utils import log_message
from datetime import datetime
import config
from langchain_core.messages import HumanMessage, AIMessage
from workflows.repeater_with_HITL import repeater_with_HITL as app
from workflows.kpi import kpi_workflow

# Load environment variables
load_dotenv()

def chatbot():
    print("Welcome to the 10-K Analyzer Chatbot. Ask your question below.")
    question = input("User: ")
    initial_input = {"question": question}
    thread = {"configurable": {"thread_id": "1"}}

    # Initialize clarifications list
    clarifications = []

    print("\nProcessing your query...\n")
    # Run the graph until the first interruption
    for event in app.stream(initial_input, thread, stream_mode="values"):
        print("Processing...")

    log_message("---ASKING USER FOR CLARIFICATION---")
    for hitl in range(3):
        # Get the latest state
        state = app.get_state(thread).values
        clarifying_questions = state.get("clarifying_questions", [])
        
        # Check if clarification is needed
        if clarifying_questions and clarifying_questions[-1]["question_type"] != "none" and len(clarifying_questions) <= 3:
            question = clarifying_questions[-1]
            question_text = question.get("question", "")
            question_options = question.get("options", None)
            question_type = question.get("question_type", "direct-answer")

            # Display the question and handle response based on the type
            if question_type in ["multiple-choice", "single-choice"] and question_options:
                idx = list(range(1, len(question['options']) + 1))
                options = '\n'.join([f"({i}) {option}" for i, option in zip(idx, question['options'])])
                user_response = input(f"{question_text}\nOptions:\n{options}\nChoose any option: ").replace(" ", "").split(',')
                answers = "; ".join([question['options'][int(i) - 1] for i in user_response])
                clarifications.append(answers)
            else:
                user_response = input(f"{question_text}: ")
                clarifications.append(user_response)

            # Update the state with the user's clarifications
            app.update_state(thread, {"clarifications": clarifications})
        else:
            log_message("No further clarifications required.")
            break

        # Run the graph to generate subsequent clarifying questions
        for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
            print("Processing...")

    for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
        print("Processing...")
    state = app.get_state(thread).values
    analysis_suggestions = state.get("analysis_suggestions", [])
    path_decided = state.get("path_decided", "")
    fast_vs_slow=state.get("fast_vs_slow","slow")

    if fast_vs_slow.strip()=="slow" and path_decided == "analysis":
        analysis_or_not = input("Do you want to get analysis done for a particular year/company? (Y/N): ")
        if analysis_or_not.strip().lower() == "y":
            combined_metadata = state["combined_metadata"]
            options = [{x.company_name: x.filing_year} for x in combined_metadata]
            analysis_subject = input(f"Select the company/year you want to run analysis on: {options}")
            analysis_topic = input(f"Select the type of analysis you want to get done: {analysis_suggestions}")
            app.update_state(thread, {"analyses_to_be_done": analysis_topic, "analysis_subject": analysis_subject})
            analysis_answer=kpi_workflow.invoke({
                "question":state.get("question",""),
                "analyses_to_be_done": analysis_topic,
                "analysis_subject": analysis_subject
            }).final_answer
            print("-------------ANALYSIS ANSWER-------------")
            print(analysis_answer)

    missing_company_year_pairs = state.get("missing_company_year_pairs", [])
    reports_to_download = []
    if missing_company_year_pairs:
        for x in missing_company_year_pairs:
            company = x["company_name"]
            year = x["filing_year"]
            print(f"We don't have data for {company} for year {year}")
            response_download = input("Do you want to download it from the web? (Y/N): ")
            if response_download.strip().lower() == "y":
                reports_to_download.append(x)

    if reports_to_download:
        app.update_state(thread, {"reports_to_download": reports_to_download})

    for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
        print("Processing...")

    # Final output
    state = app.get_state(thread).values
    print("\nFINAL ANSWER:", state["final_answer"])

if __name__ == "__main__":
    chatbot()
