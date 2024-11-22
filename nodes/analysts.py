from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
import state
from llm import llm

class Perspectives(BaseModel):
    analysts: List[state.Analyst] = Field(
        description="Comprehensive list of analysts with their roles and affiliations.",
    )

class ConclusiveAnswer(BaseModel):
    answer: str = Field(description="Final answer based on the discussion between personas.")

class AnalystResponse(BaseModel):
    current_analyst: str = Field(description="Role of the current analyst.")
    response: str = Field(description="Response provided by current analyst which adds information to the discussion.")
    next_analyst: str = Field(description="Role of the next analyst in the conversation.")

_analyst_prompt = """You are tasked with creating a set of expert analyst personas. Follow these instructions carefully:

1. First, review the question:
{question}
        
2. The User wants these personas to perform {analysis_type}. 

3. Determine the most interesting themes based upon documents, analysis type required and the question above. The number and specificity of the themes depends on the potential complexity of the question.
                    
4. Pick the AT MOST {max_analysts} themes that are distinct and cover the original question completely. 

5. Assign one analyst to each theme. The analyst is as specialised as mandated by the question and theme."""

def create_analysts(state: state.OverallState):
    """ Creates Analysts """
    question = state["question"]
    max_analysts = state["max_analysts"]
    analysis_type = state["user_response_for_analysis"]

    structured_llm = llm.with_structured_output(Perspectives)
    system_message = _analyst_prompt.format(question=question, max_analysts=max_analysts, analysis_type=analysis_type)
    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content="Generate the set of analysts.")])
    return {"analysts": analysts.analysts, "num_discussion": 0, "analyst": analysts.analysts[0]}

_agent_answer_prompt = """You are an expert analyst with the following background {goals}.\n
You are part of a discussion about solving a question with these analysts (including yourself): {analyst_info}.\n
The question about which we are discussing is:
{question}

Provide your response in a concise manner (max 1 statement) that continues the discussion with the goal of reaching a conclusive solution to the question.\n
Also output the role of the Next Analyst to whom this conversation should proceed to. Note that any Analyst may be called any number of times till final conclusion reached.\n
You may even ask some query to another analyst if needed (provide his role). As the conversation progress too much, try to arrive at a conslusion and End it.\n
If the discussion has reached to a conclusion that sufficiently responds to the question, the next_analyst should be "None".
"""

def agent_node(state: state.OverallState):
    """ Node for the Agent to answer """
    analyst_info = ", ".join(analyst.role for analyst in state['analysts'])
    context = state['messages']
    prompt = _agent_answer_prompt.format(goals=state['analyst'],question=state['question'], analyst_info=analyst_info)
    structured_prompt = ChatPromptTemplate.from_messages(
        [("system", prompt), ("human", "Your goal is to contribute to this discussion based on your specialized role. Discussion till now is: {context}")]
    )
    agent_answer_generator = structured_prompt | llm.with_structured_output(AnalystResponse)
    answer = agent_answer_generator.invoke({"context": context})
    message = answer.current_analyst + ":\n" + answer.response
    return {"messages": [message], "analyst": answer.next_analyst, "num_discussion": state['num_discussion']+1}

_conclusion_prompt = """A series of discussion took place between several expert Analysts to arrive on a conclusive answer to this question:
{question}

You are a report writer and your task is to combine/summarize and conclude this discussion inorder to generate a final answer for the question above.
"""

def combine_discussion(state: state.OverallState):
    discussion = "\n".join([msg for msg in state['messages']])
    # state["messages"].clear()
    prompt = _conclusion_prompt.format(question=state['question'])
    structured_prompt = ChatPromptTemplate.from_messages(
        [("system", prompt), ("human", "Discussion: {discussion}")]
    )
    answer_generator = structured_prompt | llm.with_structured_output(ConclusiveAnswer)
    answer = answer_generator.invoke({"discussion": discussion})
    return {"final_answer": answer.answer}