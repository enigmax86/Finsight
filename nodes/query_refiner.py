from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm

# System prompt for LLM to refine the final query, using the original query, clarifying questions, and responses
_system_prompt_for_final_query = """You are a query refiner who takes an initial query, clarifying questions, and user responses to create a final, well-structured query.\n
    Use the original question, the clarifying questions, and the user's answers to form a clear and comprehensive query ready for retrieval."""
final_query_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt_for_final_query),
        (
            "human",
            "Original query: {original_query}\nClarifying questions and responses: {clarifications}",
        ),
    ]
)
final_query_generator = final_query_prompt | llm


def refine_query(state: state.OverallState):
    clarifying_questions = state["clarifying_questions"][-1].question
    query = state["question"]
    clarifications = state["clarifications"]

    # Combine clarifying questions and responses for LLM refinement
    combined_clarifications = " | ".join(
        f"Q: {q} A: {a}" for q, a in zip(clarifying_questions, clarifications)  if type(q) == str
    ) 
    combined_clarifications += " | "
    combined_clarifications += " | ".join(
        f"Q: {q['question']} A: {a}" for q, a in zip(clarifying_questions, clarifications) if type(q) != str
    )
    # Generate the final refined query using the original query and the combined clarifications
    final_query = final_query_generator.invoke(
        {"original_query": query, "clarifications": combined_clarifications}
    )
    log_message("----FINAL REFINED QUERY FOR RETRIEVAL---")
    log_message("----" + final_query.content)

    return {"question": final_query.content}
