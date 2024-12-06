from dotenv import load_dotenv

load_dotenv()

import json
import os
import jsonlines
import uuid
from typing import Optional

from langchain_core.runnables import RunnableConfig
import config
from utils import log_message
from workflows.e2e import e2e as app

# Initialize the output log file
LOG_FILE = "e2e_log.txt"

# Function to write to log file
def write_to_log(content):
    with open(LOG_FILE, "a") as f:
        f.write(content + "\n")

def store_conversation_with_metadata(conversation_data, folder="data_convo/"):
    # Ensure the folder exists
    os.makedirs(folder, exist_ok=True)

    # Define the file path
    file_path = os.path.join(folder, "conversation_history.jsonl")

    # Append the data to the JSONL file
    with jsonlines.open(file_path, mode="a") as writer:
        writer.write(
            {
                "record_id": conversation_data["user_id"],
                "query": conversation_data["question"],
                "answer": conversation_data["answer"],
                "type": "conversational_awareness",
            }
        )

    print(f"Conversation successfully stored in {file_path}")


def get_all_available_financial_analyses():
    """
    Function to get all available financial analyses.
    """
    with open("experiments/kpis/kpis.json") as f:
        data = json.load(f)
    return [val["topic"] for val in data]


def chatbot():

    replay_thread  = None
    print("Welcome to the 10-K Analyzer Chatbot. Ask your question below.")
    question = input("Question: ")

    initial_input = {"question": question, "fast_vs_slow": "slow" , "user_id":user_id, }
    thread: RunnableConfig = {"configurable": {"thread_id": "1"}}
    to_restart_from: Optional[RunnableConfig] = None
    num_question_asked = 0
    user_id = str(uuid.uuid4())
    print("Your USER ID is", user_id)

    # Initialize clarifications list
    clarifications = []

    print("\nProcessing your query...\n")
    run = True
    while run:
        # try:
        inp = None if to_restart_from else initial_input
        # Run the graph until the first interruption
        for event in app.stream(inp, thread, stream_mode="values", subgraphs=True):
            # to_restart_from = app.update_state(
            #     thread,
            #     {"overall_retries": 1},
            # )

            # write_to_log(f"\n\n to_restart_from : {to_restart_from} \n\n")
            state_log = f"GET STATE 1\n{app.get_state(thread)}\n\n"
            state_history_log = f"GET EVENT 1\n{event}\n\n"
            # write_to_log(state_log)
            # write_to_log(state_history_log)


            # write_to_log(f"Event 2 : {event}")

            if event[1]['log_tree']:
            # print(event['log_tree'].items())
                print(list(event[1]['log_tree'].items()))
                node_name = list(event[1]['log_tree'].items())[-1][1][-1]
            else :
                node_name = "No node updated"
            snapshot = app.get_state(thread, subgraphs=True)
            checkpoint_id = snapshot.config['configurable']['checkpoint_id']
            write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")

            next_nodes = app.get_state(thread).next
            if len(next_nodes) == 0:
                run = False
                break

            print("#1", app.get_state(thread).next)
            if(app.get_state(thread).next[0] == "ask_follow_questions"):
                replay_thread = app.get_state(thread).config
                print(f"replay_thread : {replay_thread} \n dtype : {type(replay_thread)}")
                # break

        # if run == False: 



        #     # check_id = input("input likd do ( id likhna .... : )")
        #     # print(f"printing replay thread : {replay_thread}")
        # for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
        #     state_log = f"GET STATE 5\n{app.get_state(thread)}\n\n"
        #     state_history_log = f"GET STATE HISTORY 5\n{event}\n\n"
        #     # write_to_log(state_log)
        #     # write_to_log(state_history_log)

        #     log_tree = event[1].get("log_tree" , None)
        #     if log_tree:
        #     # print(event['log_tree'].items())
        #         print(list(event[1]['log_tree'].items()))
        #         node_name = list(event[1]['log_tree'].items())[-1][1][-1]
        #     else :
        #         node_name = "No node updated"
        #     snapshot = app.get_state(thread, subgraphs=True)
        #     checkpoint_id = snapshot.config['configurable']['checkpoint_id']
        #     write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


        #     print("**Checkpoint**", app.get_state(thread).next)
        #     next_nodes = app.get_state(thread).next
        #     if len(next_nodes) == 0:
        #         run = False
        #         break
        # If the thread has completed, break out of the loop
        # This happens when split_path_decider_1 has chosen `general`

        # first interrupt: after ask_clarifying_questions
        log_message("---ASKING USER FOR CLARIFICATION---")
        while num_question_asked < config.MAX_QUESTIONS_TO_ASK:
            # Get the latest state
            state = app.get_state(thread).values
            clarifying_questions = state.get("clarifying_questions", [])

            if (
                len(clarifying_questions) == 0
                or len(clarifying_questions) > config.MAX_QUESTIONS_TO_ASK
                or clarifying_questions[-1]["question_type"] == "none"
            ):
                log_message("No further clarifications required.")
                break

            question = clarifying_questions[-1]
            question_text = question.get("question", "")
            question_options = question.get("options", None)
            question_type = question.get("question_type", "direct-answer")

            if (
                question_type in ["multiple-choice", "single-choice"]
                and question_options
            ):
                idx = list(range(1, len(question["options"]) + 1))
                options = "\n".join(
                    [
                        f"({i}) {option}"
                        for i, option in zip(idx, question["options"])
                    ]
                )
                user_response = (
                    input(
                        f"{question_text}\nOptions:\n{options}\nChoose any option: "
                    )
                    .replace(" ", "")
                    .split(",")
                )
                answers = "; ".join(
                    [question["options"][int(i) - 1] for i in user_response]
                )
                clarifications.append(answers)
            else:
                user_response = input(f"{question_text}: ")
                clarifications.append(user_response)

            app.update_state(thread, {"clarifications": clarifications})
            num_question_asked += 1

            # Continue the conversation till all clarifications are asked
            for event in app.stream(
                None, thread, stream_mode="values", subgraphs=True
            ):
                state_log = f"GET STATE 2\n{app.get_state(thread)}\n\n"
                state_history_log = f"GET STATE HISTORY 2\n{event}\n\n"
                # write_to_log(state_log)
                # write_to_log(state_history_log)
                 
                if event[1]['log_tree']:
                # print(event['log_tree'].items())
                    # print(list(event[1]['log_tree'].items()))
                    node_name = list(event[1]['log_tree'].items())[-1][1][-1]
                else :
                    node_name = "No node updated"
                snapshot = app.get_state(thread, subgraphs=True)
                checkpoint_id = snapshot.config['configurable']['checkpoint_id']
                write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


                print("#2", app.get_state(thread).next)

        # second interrupt: after identify missing reports
        state = app.get_state(thread).values
        missing_company_year_pairs = state.get("missing_company_year_pairs", [])
        reports_to_download = []
        if missing_company_year_pairs:
            for x in missing_company_year_pairs:
                company = x["company_name"]
                year = x["filing_year"]
                print(f"We don't have data for {company} for year {year}")
                response_download = input(
                    "Do you want to download it from the web? (Y/N): "
                )
                if response_download.strip().lower() == "y":
                    reports_to_download.append(x)
        if reports_to_download:
            app.update_state(thread, {"reports_to_download": reports_to_download})

        for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
            state_log = f"GET STATE 3\n{app.get_state(thread)}\n\n"
            state_history_log = f"GET STATE HISTORY 3\n{event}\n\n"
            # write_to_log(state_log)
            # write_to_log(state_history_log)
             
            if event[1]['log_tree']:
            # print(event['log_tree'].items())
                # print(list(event[1]['log_tree'].items()))
                node_name = list(event[1]['log_tree'].items())[-1][1][-1]
            else :
                node_name = "No node updated"
            snapshot = app.get_state(thread, subgraphs=True)
            checkpoint_id = snapshot.config['configurable']['checkpoint_id']
            write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


            print("#3", app.get_state(thread).next)

        # third interrupt: after download missing reports
        state = app.get_state(thread).values
        fast_vs_slow = state.get("fast_vs_slow", "slow")
        if fast_vs_slow.strip() == "slow":
            analysis_or_not = input(
                "Do you want to get analysis done for a particular year/company? (Y/N): "
            )
            if analysis_or_not.strip().lower() in ["y", "yes"]:
                # Let the user choose the company/year to run analysis on

                combined_metadata = state["combined_metadata"]
                options = [
                    {
                        "company_name": x["company_name"],
                        "filing_year": x["filing_year"],
                    }
                    for x in combined_metadata
                ]
                print("Select the company/year you want to run analysis on:")
                for i, option in enumerate(options, start=1):
                    print(
                        f"{i}: {option['company_name']} ({option['filing_year']})"
                    )

                # Get the user input as a number
                selected_options = (
                    input("Enter the option number: ").replace(" ", "").split(",")
                )
                selected_options = [int(i) - 1 for i in selected_options]

                analysis_suggestions = state.get("analysis_suggestions", None)
                if analysis_suggestions is None or len(analysis_suggestions) == 0:
                    analysis_suggestions = get_all_available_financial_analyses()

                # Let the user choose the type of analysis to run
                idx = list(range(1, len(analysis_suggestions) + 1))
                analysis_options = "\n".join(
                    [
                        f"({i}) {option}"
                        for i, option in zip(idx, analysis_suggestions)
                    ]
                )
                analysis_topics = (
                    input(
                        f"Select the type of analysis you want to get done:\n{analysis_options}\nChoose any options: "
                    )
                    .replace(" ", "")
                    .split(",")
                )
                analysis_topics = [
                    analysis_suggestions[int(i) - 1].lower()
                    for i in analysis_topics
                ]

                app.update_state(
                    thread,
                    {
                        "analyses_to_be_done": analysis_topics,
                        "analysis_companies_by_year": [
                            options[selected_option]
                            for selected_option in selected_options
                        ],
                    },
                )

        for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
            state_log = f"GET STATE 4\n{app.get_state(thread)}\n\n"
            state_history_log = f"GET STATE HISTORY 4\n{event}\n\n"
            # write_to_log(state_log)
            # write_to_log(state_history_log)

             
            if event[1]['log_tree']:
            # print(event['log_tree'].items())
                # print(list(event[1]['log_tree'].items()))
                node_name = list(event[1]['log_tree'].items())[-1][1][-1]
            else :
                node_name = "No node updated"
            snapshot = app.get_state(thread, subgraphs=True)
            checkpoint_id = snapshot.config['configurable']['checkpoint_id']
            write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


            print("#4", app.get_state(thread).next)
        for event in app.stream(None, thread, stream_mode="values", subgraphs=True):
            state_log = f"GET STATE 5\n{app.get_state(thread)}\n\n"
            state_history_log = f"GET STATE HISTORY 5\n{event}\n\n"
            # write_to_log(state_log)
            # write_to_log(state_history_log)

             
            if event[1]['log_tree']:
            # print(event['log_tree'].items())
                # print(list(event[1]['log_tree'].items()))
                node_name = list(event[1]['log_tree'].items())[-1][1][-1]
            else :
                node_name = "No node updated"
            snapshot = app.get_state(thread, subgraphs=True)
            checkpoint_id = snapshot.config['configurable']['checkpoint_id']
            write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


            print("#5", app.get_state(thread).next)

        # If we reach here, it means the thread has completed successfully

        state = app.get_state(thread).values
        print("\nFINAL ANSWER:", state["final_answer"])


        check_id = input("id likh do : ")
        thread: RunnableConfig = {"configurable": {'thread_id': '1' , 'checkpoint_ns' : '' ,'checkpoint_id' : check_id}} # Working 

        print(f"\n {thread} \n")
        thread = app.update_state( # Not Working
            thread , 
             {"question": "Who is Elon musk ?"},
        )

        print(f"\n {thread} \n")
        for event in app.stream(None , thread ,stream_mode ="values" , subgraphs = True ):
        #     state_log = f"GET STATE 5\n{app.get_state(thread)}\n\n"
        #     state_history_log = f"GET STATE HISTORY 5\n{event}\n\n"
        #     write_to_log(state_log)
        #     write_to_log(state_history_log)

        #     log_tree = event[1].get("log_tree" , None)
        #     if log_tree:
        #     # print(event['log_tree'].items())
        #         print(list(event[1]['log_tree'].items()))
        #         node_name = list(event[1]['log_tree'].items())[-1][1][-1]
        #     else :
        #         node_name = "No node updated"
        #     snapshot = app.get_state(thread, subgraphs=True)
        #     checkpoint_id = snapshot.config['configurable']['checkpoint_id']
        #     write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


            print("[ After_Checkpoint ] : ", app.get_state(thread).next)
        # break

        
        # except Exception as e:
        #     print(f"Error: {e}")
        #     inp = input("An error occurred, would you like to retry? ")
        #     if inp.lower() not in ["y", "yes"]:
        #         break

            # last_state = next(event)
            # overall_retries = last_state.values.get("overall_retries", 0)
        #     if overall_retries >= config.MAX_RETRIES:
        #         print("Max retries exceeded! Exiting...")
        #         break

            # to_restart_from = app.update_state(
            #     last_state.config,
            #     {"overall_retries": overall_retries + 1},
            # )
        #     print("Retrying...")

        
def chatbot2():
    my_state = {'question': 'Final query: Compare and rank the investability of the following tech companies—Alphabet, Amazon, Apple, and Meta—based on their potential for both short-term (2-5 years) and long-term (10-20 years) investment in the current financial market. The comparison should consider the following metrics: financial performance (including revenue growth and profit margins), market position and competitive advantage, valuation metrics (such as P/E ratio and market cap), and risk factors (including volatility and regulatory risks).', 'combined_citations': [], 'final_answer': 'none', 'combined_documents': [], 'missing_company_year_pairs': [{'company_name': 'alphabet', 'filing_year': '2024'}], 'persona_specific_answers': [], 'persona_generated_questions_using_supervisor': [], 'persona_generated_answers_using_supervisor': [], 'path_decided': 'financial', 'decomposed_questions': [], 'decomposed_answers': [], 'qa_pairs': [], 'question_store': [], 'subquestion_store': [], 'analysis_suggestions': ['Profitability Analysis', 'Valuation Analysis', 'Trend Analysis', 'Risk Analysis', 'SWOT Analysis', 'Industry Analysis and Benchmarks', 'Liquidity Analysis', 'Capital Structure Analysis', 'Scenario Analysis', 'Cashflow Analysis', 'Working Capital Analysis', 'Debt Management Analysis', 'Break Even Analysis', 'Customer Lifetime Value Analysis', 'Employee Productivity Analysis', 'Evaluation Efficiency'], 'analysis_companies_by_year': [{'company_name': 'Alphabet', 'filing_year': '2024'}], 'analyses_to_be_done': ['evaluation efficiency'], 'kpi_answer': '', 'clarifying_questions': [{'question': 'Which specific tech companies would you like to include in the investability comparison?', 'question_type': 'multiple-choice', 'options': ['Alphabet', 'Amazon', 'Apple', 'Meta', 'Microsoft', 'Nvidia', 'Tesla', 'All available companies']}, {'question': 'What specific metrics or factors should be considered for ranking the investability of these companies?', 'question_type': 'multiple-choice', 'options': ['Financial performance (e.g., revenue growth, profit margins)', 'Market position and competitive advantage', 'Valuation metrics (e.g., P/E ratio, market cap)', 'Risk factors (e.g., volatility, regulatory risks)']}, {'question': 'What time frame should the analysis focus on for the investability comparison?', 'question_type': 'multiple-choice', 'options': ['Short-term (2-5 years)', 'Long-term (10-20 years)', 'Both short-term and long-term']}, {'question': None, 'question_type': 'none', 'options': None}], 'clarifications': ['Alphabet; Amazon; Apple; Meta', 'Financial performance (e.g., revenue growth, profit margins); Market position and competitive advantage; Valuation metrics (e.g., P/E ratio, market cap); Risk factors (e.g., volatility, regulatory risks)', 'Both short-term and long-term'], 'fast_vs_slow': 'slow', 'image_path': '', 'image_url': '', 'image_desc': '', 'query_safe': True, 'prev_node': 'identify_missing_reports//40e63870-da1c-4023-8647-238da475239c', 'log_tree': {'': ['check_safety//a5a18116-a2ab-47c4-a76e-9ed578109621'], 'check_safety//a5a18116-a2ab-47c4-a76e-9ed578109621': ['combine_conversation_history//3c500d3e-7ce1-46c1-bb16-c33e38f00451'], 'combine_conversation_history//3c500d3e-7ce1-46c1-bb16-c33e38f00451': ['ask_clarifying_questions//519c5006-997f-4aa9-ac01-8f6ad7be0b4e'], 'ask_clarifying_questions//519c5006-997f-4aa9-ac01-8f6ad7be0b4e': ['refine_query//3dce7a75-ec3c-4abc-80c8-bd6e16888b41'], 'refine_query//3dce7a75-ec3c-4abc-80c8-bd6e16888b41': ['ask_clarifying_questions//1a6cde8b-3285-4655-a165-cdd70b1cfa7b'], 'ask_clarifying_questions//1a6cde8b-3285-4655-a165-cdd70b1cfa7b': ['refine_query//43b66423-9895-4dd3-915d-6e61679c8fca'], 'refine_query//43b66423-9895-4dd3-915d-6e61679c8fca': ['ask_clarifying_questions//9af6cc37-c3bc-4947-a080-41971da207eb'], 'ask_clarifying_questions//9af6cc37-c3bc-4947-a080-41971da207eb': ['refine_query//4211b645-20cc-418e-bb85-b1270c42860e'], 'refine_query//4211b645-20cc-418e-bb85-b1270c42860e': ['ask_clarifying_questions//8a7d54f4-5faa-4656-8485-5db4f60df306'], 'ask_clarifying_questions//8a7d54f4-5faa-4656-8485-5db4f60df306': ['identify_missing_reports//40e63870-da1c-4023-8647-238da475239c']}, 'combined_metadata': [{'company_name': 'Alphabet', 'filing_year': '2024'}, {'company_name': 'Amazon', 'filing_year': None}, {'company_name': 'Apple', 'filing_year': None}, {'company_name': 'Meta', 'filing_year': None}], 'persona_last_nodes': '', 'combine_answer_parents': ''}


    thread: RunnableConfig = {"configurable": {'thread_id': '1' , 'checkpoint_id' : '1efb2774-b9bd-67d4-800f-46dcd777113d'}}        
    for event in app.stream(my_state, thread, stream_mode="values", subgraphs=True):
        state_log = f"GET STATE 5\n{app.get_state(thread)}\n\n"
        state_history_log = f"GET STATE HISTORY 5\n{event}\n\n"
        write_to_log(state_log)
        write_to_log(state_history_log)

        log_tree = event[1].get("log_tree" , None)
        if log_tree:
        # print(event['log_tree'].items())
            print(list(event[1]['log_tree'].items()))
            node_name = list(event[1]['log_tree'].items())[-1][1][-1]
        else :
            node_name = "No node updated"
        snapshot = app.get_state(thread, subgraphs=True)
        checkpoint_id = snapshot.config['configurable']['checkpoint_id']
        write_to_log(f" \n node_name : {node_name} \n checkpoint_id : {checkpoint_id}\n\n")


        print("#5", app.get_state(thread).next)

if __name__ == "__main__":
    chatbot()
    