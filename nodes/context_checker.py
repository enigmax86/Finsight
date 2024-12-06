from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
import os
import state
import jsonlines
import nodes
from llm import llm
from utils import log_message
import uuid
import config
from utils import send_logs
from config import LOGGING_SETTINGS

class ContextCheckerDecision(BaseModel):
    """Decide if query refinement with conversational context is required."""
    context_required: bool = Field(
        description="Boolean indicating if context from the conversation history is required for the query."
    )

_system_prompt_context_checker = """
You are a system tasked with determining if the user's input requires refinement with prior conversational history.
Your responsibilities:
1. Analyze the user's input for ambiguity or missing context.
2. Decide if prior conversational history is necessary for clarifying the user's intent.
3. Return only a boolean value indicating whether context is required (true/false).
Return False if user's query can be answered directly.
"""

def check_context(state: state.OverallState):
    messages = state.get("messages", [])
    user_id=state["user_id"]
    num_messages = len(messages)
    if num_messages==0:
        file_path = os.path.join("data_convo", "conversation_history.jsonl")
        if os.path.exists(file_path):
            log_message(f"Loading conversation history from {file_path}.")
            with jsonlines.open(file_path) as reader:
                for record in reader:
                    if record["record_id"] == user_id:
                        messages.append(HumanMessage(role="User", content=record["query"]))
                        messages.append(AIMessage(role="Chatbot", content=record["answer"]))
        else:
            log_message(f"No external conversation history found in {file_path}.")

    if num_messages == 0:
        log_message("No conversational history available.")
        recent_messages = "No prior conversation history available."
    else:
        log_message(
            f"Using the last {min(config.NUM_PREV_MESSAGES, num_messages)} messages for context."
        )
        recent_messages = "\n".join(
            f"{msg.role}: {msg.content}" for msg in messages[-config.NUM_PREV_MESSAGES :]
        )

    # Construct prompt for the context-checker node
    query = state["question"]
    decision_prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=_system_prompt_context_checker),
            HumanMessage(content=f"Recent Messages:\n{recent_messages}\nQuery: {query}"),
        ]
    )

    # Decision making
    decision_pipeline = decision_prompt | llm.with_structured_output(ContextCheckerDecision)
    decision_data: ContextCheckerDecision = decision_pipeline.invoke({})  # type: ignore
    log_message(f"Context Required: {decision_data.context_required}")

    # # Logging the execution tree
    # id = str(uuid.uuid4())
    # child_node = nodes.check_context.__name__ + "//" + id
    # parent_node = state.get("prev_node", "START")
    # log_tree = {}

    # if not LOGGING_SETTINGS["check_context"]:
    #     child_node = parent_node

    # log_tree[parent_node] = [child_node]

    # # Send server logs
    # send_logs(
    #     parent_node=parent_node,
    #     curr_node=child_node,
    #     child_node=None,
    #     input_state=state,
    #     output_state={"context_required": decision_data.context_required},
    #     text=child_node.split("//")[0],
    # )

    return {"context_required": decision_data.context_required, "messages":messages}
