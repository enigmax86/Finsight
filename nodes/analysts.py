from typing import List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import state
import functools
from llm import llm

class Perspectives(BaseModel):
    analysts: List[state.Analyst] = Field(
        description="Comprehensive list of analysts with their roles and affiliations.",
    )

_analyst_prompt = """You are tasked with creating a set of AI analyst personas. Follow these instructions carefully:

1. First, review the question:
{question}
        
2. Determine the most interesting themes based upon documents and / or the question above.
                    
4. Pick the top {max_analysts} themes.

5. Assign one analyst to each theme."""

def create_analysts(state: state.OverallState):
    """ Creates Analysts """
    question = state["question"]
    max_analysts = state["max_analysts"]

    structured_llm = llm.with_structured_output(Perspectives)
    system_message = _analyst_prompt.format(question=question, max_analysts=max_analysts)
    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content="Generate the set of analysts.")])
    return {"analysts": analysts.analysts, "messages": [question]}

_agent_answer_prompt = """You are an analyst with expertise in: {goals}.

Your goal is to contribute to the conversation based on your specialized role. The last dicussion was:
{context}

The question about which we are discussion is:
{question}

Provide your opinion in a concise manner to continue the discussion till a conclusion to the question is reached.
"""

def agent_node(state):
    """ Node for the Agent to answer """
    system_message = _agent_answer_prompt.format(goals=state['analyst'], context=state['messages'][-1], question=state['question'])
    answer = llm.invoke([SystemMessage(content=system_message)]+state['messages']).content
    return {"messages": [answer]}
