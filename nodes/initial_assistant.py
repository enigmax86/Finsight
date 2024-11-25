from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

import state
import config
from llm import llm
from utils import log_message


class QueryDraftDecision(BaseModel):
    """Draft a refined query and determine routing."""

    refined_question: str = Field(
        description="The refined question incorporating conversation history."
    )
    trigger_rag_pipeline: bool = Field(
        description="A boolean indicating whether the RAG pipeline should be triggered."
    )


_system_prompt = """
You are a conversational system tasked with determining whether the user's input requires a retrieval process. 
Using the provided conversation history and the user's latest query:
1. Maintain the conversational context while analyzing the user's intent.
2. Decide if the query requires information retrieval, particularly if it seeks factual, external, or context-specific knowledge that extends beyond the current discussion.
3. If retrieval is required, frame a refined version of the query that incorporates relevant conversational context and the user's intent accurately.
4. If retrieval is not required, preserve the user's message as-is without modification.

Respond strictly in the following format:
- `{{"trigger_rag_pipeline": true, "refined_question": "<refined_query>"}}`
  if retrieval is required, replacing `<refined_query>` with the refined version of the query.
- `{{"trigger_rag_pipeline": false, "refined_question": "<user_message>"}}`
  if retrieval is not required, replacing `<user_message>` with the original user message.
"""


decision_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        (
            "human",
            "Conversation history: \n\n {conversation_history} \n\n New query: {question}",
        ),
    ]
)
query_decider = decision_prompt | llm.with_structured_output(QueryDraftDecision)


def process_query(state: state.OverallState):
    num_messages = len(state["messages"])
    if num_messages == 0:
        log_message("No conversation history available.")
        conversation_history = "No prior conversation history available."
    else:
        log_message(
            f"Using the last {min(config.NUM_PREV_MESSAGES, num_messages)} messages for context.",
        )
        conversation_history = "\n".join(
            f"{msg.role}: {msg.content}"
            for msg in state["messages"][-config.NUM_PREV_MESSAGES :]
        )

    new_query = state["question"]
    new_message = HumanMessage(role="User", content=new_query)
    log_message(f"User : {new_query}")
    log_message("-----PROCESSING NEW QUERY BASED ON MESSAGE HISTORY-----")

    # Invoke the LLM for decision-making and query drafting
    decision_data = query_decider.invoke(
        {"conversation_history": conversation_history, "question": new_query}
    )

    log_message(f"Refined Question: {decision_data.refined_question}")
    log_message(f"Trigger RAG Pipeline: {decision_data.trigger_rag_pipeline}")

    if decision_data.trigger_rag_pipeline:
        log_message("RAG pipeline will be triggered.")
        return {
            "question": decision_data.refined_question,
            "messages": [new_message],
            "final_answer": "none",
        }
    else:
        log_message("RAG pipeline will NOT be triggered. Generating direct answer.")

        # Generate direct answer using conversation history and the refined query
        answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful assistant. Use the provided conversation history and refined query to directly answer the query.",
                ),
                (
                    "human",
                    "Conversation history: \n\n {conversation_history} \n\n Refined query: {refined_question}",
                ),
            ]
        )

        answer_generator = answer_prompt | llm  # Use LLM to generate an answer
        direct_answer = answer_generator.invoke(
            {
                "conversation_history": conversation_history,
                "refined_question": new_query,
            }
        )

        # Store the generated answer in the state
        # state["final_answer"] = direct_answer.text
        log_message(f"Direct Answer Generated: {direct_answer.content}")

        return {
            "question": new_query,
            "messages": [new_message],
            "final_answer": direct_answer.content,
        }
