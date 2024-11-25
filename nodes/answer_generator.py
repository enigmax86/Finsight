from pydantic import BaseModel, Field
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import state
from llm import llm
from utils import log_message


# TODO: how to have inline citations ( how to uniquely identify citations when combing them in the answer)
class Citation(BaseModel):
    """Schema for a single citation."""

    citation_content: str = Field(
        description="The text for the citation, e.g., name of the PDF or document."
    )
    page: int = Field(description="Page number of the cited content.")
    file_path: str = Field(description="Path of the PDF file or document.")


class GeneratedAnswerOutput(BaseModel):
    """Schema for the structured output of the generate_answer function."""

    main_answer: str = Field(
        description="The main answer as a single markdown formatted string."
    )
    citations: list[Citation] = Field(
        description="A list of citations relevant to the answer."
    )


prompt = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

**Instructions:**
1. Provide the main answer as a markdown formatted string. 
2. Provide citations as a structured list of dictionaries. Each dictionary should contain:
    - "citation_content": The text for the citation (e.g., name of the PDF or title of the document).
    - "page": Page number of the cited content.
    - "file_path": Path of the PDF file or document.
3. Make sure to output citations as None if there is nothing to cite in the answer. 

Question: {question}

Context: {context}

Answer: """
)
rag_chain = prompt | llm.with_structured_output(GeneratedAnswerOutput)


def generate_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    Returns structured output.
    """
    question = state["question"]
    documents = state["documents"]

    res: GeneratedAnswerOutput = rag_chain.invoke({"context": documents, "question": question})  # type: ignore

    state["answer"] = res.main_answer
    state["citations"] = [citation.model_dump() for citation in res.citations]

    return state


web_generator_prompt = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

- Provide clear and concise answers (maximum three sentences).
- Use numbered citations in the text (e.g., [1], [2], etc.) to refer to specific sources in the citation list.
- In the citations list make sure to include the parent document (PDF) title and page number
- At the end of your answer, provide a numbered list of citations, formatted as: `Sources: ([1] Website Title, website source)`

Question: {question}

Context: {context}

Answer: """
)
rag_chain_web = web_generator_prompt | llm | StrOutputParser()


def generate_web_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    """
    question_group_id = state.get("question_group_id", 1)
    # log_message("---GENERATE---",f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]

    log_message(f"web_documents: {documents}", f"question_group{question_group_id}")
    answer: str = rag_chain_web.invoke({"context": documents, "question": question})
    log_message(
        f"-------FINAL ANSWER GENERATION--------\n------ {answer}",
        f"question_group{question_group_id}",
    )
    return {"documents": documents, "question": question, "answer": answer}
