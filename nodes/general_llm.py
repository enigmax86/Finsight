from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

import state
from llm import llm
from utils import log_message


class LLM_Response(BaseModel):
    answer: Optional[str] = Field(default=None, description="Just LLM response")


_system_prompt = """
You are a helpful chat assistant. Your task is to assist the user in answering their queries. You should be friendly, professional, and provide accurate information.
"""

prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt), ("human", "User query: {query}")]
)

llm_response = prompt | llm.with_structured_output(LLM_Response)


def general_llm(state: state.OverallState):
    log_message("---LLM ANSWERING FROM KNOWLEDGE---")
    query = state["question"]

    llm_output = llm_response.invoke({"query": query})

    return {
        "final_answer": llm_output.answer,
        "messages": [AIMessage(role="Chatbot", content=llm_output.answer)],
    }
