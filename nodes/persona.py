from typing import List
from pydantic import BaseModel, Field
from langchain.prompts import ChatPromptTemplate
from langchain.tools import tool

import state, config
from workflows.rag_e2e import rag_e2e
from llm import llm


class Persona(BaseModel):
    role: str = Field(
        description="Role of the persona in the context of the question.",
    )
    description: str = Field(
        description="Description of the persona. Its focus, concerns, and motives.",
    )

    @property
    def persona(self) -> str:
        return f"Role: {self.role}\nDescription: {self.description}\n"


class PersonasGenerationOutput(BaseModel):
    personas: List[Persona] = Field(
        description="Comprehensive list of personas with their roles and descriptions.",
    )


# 2. The user wants these personas to perform the following types of analysis: {analysis_type}.
_create_personas_system_prompt = """You are tasked with creating a set of expert analyst personas in order to efficiently and effectively answer a question related to finance. Follow these instructions carefully:

1. First, review the question: {question}
2. Determine the most key themes based upon documents, analysis type required and the question above. The number and specificity of the themes depends on the potential complexity of the question.
3. Pick the AT MOST {max_analysts} themes that are distinct and cover the original question completely. 
4. Assign one analyst to each theme. The analyst is as specialised as mandated by the question and theme.
5. Avoid creating redundant or overlapping themes. Each theme should be unique and cover a distinct aspect of the question.
6. Don't create personas for data analysis, data collection, or data processing. Focus on the analysis and interpretation of the data.
7. Assume each persona will have the necessary data and tools to perform their analysis.
"""
create_personas_prompt = ChatPromptTemplate.from_template(
    _create_personas_system_prompt
)

personas_creator = create_personas_prompt | llm.with_structured_output(
    PersonasGenerationOutput
)


def create_persona(state: state.OverallState):
    question = state["question"]

    personas: list[Persona] = personas_creator.invoke({"question": question, "max_analysts": config.MAX_PERSONAS_GENERATED}).personas  # type: ignore

    if len(personas) > config.MAX_PERSONAS_GENERATED:
        personas = personas[: config.MAX_PERSONAS_GENERATED]

    return {
        "personas": [persona.model_dump() for persona in personas],
    }


class PersonaSpecificQuestion(BaseModel):
    analyst_index: int = Field(
        description="Index of the analyst in the list of analysts.",
    )
    question: str = Field(
        description="Specific question for the analyst to answer.",
    )


class PersonaSpecificQuestionGenerationOutput(BaseModel):
    questions: List[PersonaSpecificQuestion] = Field(
        description="List of specific questions for each analyst.",
    )


_persona_specific_question_creator_system_prompt = """You are a an expert leading a team of financial analysts, tasked with answering the following question: {question}.
Your team of analysts consists of the following members:
{analysts}.

Using your expertise, break the given question down into smaller questions for each of the analysts. Each question should be specific to the analyst's area of expertise and should be designed to help them answer the main question effectively.
"""
persona_specific_question_creator_prompt = ChatPromptTemplate.from_template(
    _persona_specific_question_creator_system_prompt
)
persona_specific_question_creator = (
    persona_specific_question_creator_prompt
    | llm.with_structured_output(PersonaSpecificQuestionGenerationOutput)
)


def create_persona_specific_questions(state: state.OverallState):
    question = state["question"]
    personas = state["personas"]

    persona_specific_questions: list[
        PersonaSpecificQuestion
    ] = persona_specific_question_creator.invoke(
        {
            "question": question,
            "analysts": "\n".join(
                [
                    f"{index + 1}. {persona['role']}: {persona['description']}"
                    for index, persona in enumerate(personas)
                ]
            ),
        }
    ).questions  # type: ignore

    return {
        "persona_specific_questions": [
            persona_specific_question.question
            for persona_specific_question in persona_specific_questions
        ]
    }


_answer_using_persona_system_prompt = """You are a financial analyst with the following role:
{role}: {description}.

You are tasked with answering the following question: {question}.

## Instructions:
1. You have access to the question answering tool which can answer any given question by retrieving the necessary information from documents.
2. You have to use your expertise and knowledge to craft a new question that is specific to your role and will help answer the main question effectively. Get the answer to this question by using the tool.
3. If you think that the question is already specific enough, you can directly use the tool to get the answer.
4. You can also refer to the questions that have already been asked and answered by other analysts. This will help you in crafting a more specific question.
5. Don't ask questions similar to the ones that have already been asked. Each question should be unique and cover a distinct aspect of the main question.
6. Once you think that the questions already asked are sufficient, you can directly combine the answers appropriately without losing facts to get the final answer to the main question.

Here is the list of questions that you have already asked along with their answers:
{previous_questions_and_answers}

NOTE: You can only ask a maximum of {max_questions} questions before you have to combine the answers to get the final answer.
"""


@tool
def rag_tool(question: str) -> str:
    """Call this tool to get an answer to a question using the RAG model."""
    res = rag_e2e.invoke({"question": question})
    return res["answer"]


answer_using_persona_prompt = ChatPromptTemplate.from_template(
    _answer_using_persona_system_prompt
)
_answer_using_persona = answer_using_persona_prompt | llm.bind_tools([rag_tool])

_answer_combiner_using_persona_system_prompt = """You are a financial analyst with the following role:
{role}: {description}.

You are tasked with answering the following question: {question}.

## Instructions:
1. You should refer to the questions that have already been asked and answered by other analysts.
2. Combine the answers appropriately without losing facts to get the final answer to the main question.

Here is the list of questions that you have already asked along with their answers:
{previous_questions_and_answers}
"""

answer_combiner_using_persona_prompt = ChatPromptTemplate.from_template(
    _answer_combiner_using_persona_system_prompt
)
_answer_combiner_using_persona = answer_combiner_using_persona_prompt | llm


def answer_using_persona(state: state.PersonaState) -> state.PersonaState:
    question = state["persona_question"]
    persona = state["persona"]
    messages = state["persona_messages"]

    prev_questions = []
    prev_answers = []
    for message in messages:
        if message.type == "ai" and message.tool_calls:
            prev_questions.append(message.tool_calls[0]["args"]["question"])
        elif message.type == "tool":
            prev_answers.append(message.content)

    combined_qas = "\n\n".join(
        [f"Q: {q}\nA: {a}" for q, a in zip(prev_questions, prev_answers)]
    )

    if len(prev_questions) >= config.MAX_QUESTIONS_GENERATED_BY_EACH_PERSONA:
        res = _answer_combiner_using_persona.invoke(
            {
                "role": persona["role"],
                "description": persona["description"],
                "question": question,
                "previous_questions_and_answers": combined_qas,
            }
        )
    else:
        res = _answer_using_persona.invoke(
            {
                "role": persona["role"],
                "description": persona["description"],
                "question": question,
                "previous_questions_and_answers": combined_qas,
                "max_questions": config.MAX_QUESTIONS_GENERATED_BY_EACH_PERSONA,
            }
        )

    return {"persona_messages": [res]}


def get_persona_answer(state: state.PersonaState):
    return {"persona_specific_answers": [state["persona_messages"][-1].content]}


def combine_persona_specific_answers(state: state.OverallState):
    persona_specific_answers = state["persona_specific_answers"]

    return {
        "final_answer": "\n".join(persona_specific_answers),
    }
