from pydantic import BaseModel, Field
from typing import Optional
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

import state
from llm import llm
from utils import log_message


basic_citation_prompt = ChatPromptTemplate.from_template( """
You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

- Provide clear and concise answers (maximum three sentences).
- Use inline citations in the text (e.g., [[1/<filename.txt>/<page_no.>]], [[2/<filename2.txt/<page_no2.>]], etc.) to refer to specific sources in the citation list.
- In the citations list make sure to include the parent document (PDF) title and page number
- At the end of your answer, provide a numbered list of citations, formatted as:
Sources : ( [1] Parent Document Title, path to the document , Page Number )

Make sure to include the actual filename , filepath , page number and not just this string. 

Question: {question}

Context: {context}

Answer: 
""")

rag_chain_basic = basic_citation_prompt | llm | StrOutputParser()

def generate_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    """

    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    # RAG generation
    answer: str = rag_chain_basic.invoke({"context": documents, "question": question})
    return {"documents": documents, "question": question, "answer": answer}



# TODO: how to have inline citations ( how to uniquely identify citations when combing them in the answer)
class Citation(BaseModel):
    """Schema for a single citation."""
    citation_content: Optional[str] = Field(description="The exact sentence for which citation is being added.")
    page: Optional[int] = Field(description="Page number of the cited content.")
    file_name: Optional[str] = Field(description = "Name of the PDF file or document.")
    file_path: Optional[str] = Field(description="Path of the PDF file or document.")


class GeneratedAnswerOutput(BaseModel):
    """Schema for the structured output of the generate_answer function."""

    main_answer: str = Field(
        description="The main answer as a single markdown formatted string."
    )
    citations: Optional[list[Citation]] = Field(
        description="A list of citations relevant to the answer."
    )


prompt = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

**Instructions:**
1. Provide the main answer as a markdown formatted string. 
2. Provide citations as a structured list of dictionaries. Each dictionary should contain:
    - "citation_content": The exact sentence for which citation is being added.
    - "page": Page number of the cited content.
    - "file_name" : Name of the PDF file or document.
    - "file_path": Path of the PDF file or document.
3. Make sure to output citations as None if there is nothing to cite in the answer. 

**Output Format:**
{{
  "main_answer": "<Main Answer>",
  "citations": [
    {{
      "citation_content": "<The exact sentence for which citation is being added>",
      "page": <Page Number>,
      "file_name" : <Name of the PDF file or document>,
      "file_path": "<Path to the Document>"
    }},
    ...
  ]
}}

Question: {question}

Context: {context}

Answer: """
)
rag_chain = prompt | llm.with_structured_output(GeneratedAnswerOutput)


def generate_answer_with_citation_state(state: state.InternalRAGState):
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


class AnswerWithCitationOutput(BaseModel):
    """Schema for the output with citations."""
    final_answer: str = Field(description="The final answer with inline citations and sources.")

citation_adder_prompt = """
You are tasked with adding inline citations and a list of sources to a given answer. 
The citations are provided as a list of dictionaries containing specific content, page numbers, file names, and file paths.

Your tasks:
1. Identify where each citation's `citation_content` matches the `final_answer`.
2. Add an inline citation in the format `[<number>]` immediately after the matching sentence in the answer.
3. At the end of the answer, include a "Sources" section listing all the citations with their corresponding numbers. Each source should include:
   - Citation number (matching the inline citation).
   - File name.
   - Page number.
   - File path.

Ensure:
- Inline citations are correctly numbered.
- The sources list at the end corresponds accurately to the inline citations.

Input:
- Answer: {final_answer}
- Citations: {combined_citations}

Output:
The answer with inline citations and the sources list.
"""


citation_adder_prompt_template = ChatPromptTemplate.from_template(citation_adder_prompt)

citation_adder = citation_adder_prompt_template | llm.with_structured_output(AnswerWithCitationOutput)

def append_citations(state: state.OverallState):
    """
    Generate final answer with inline citations and sources using LLM.
    """
    combined_citations = state["combined_citations"]
    final_answer = state["final_answer"]

    # Prepare input for the LLM
    input_data = {
        "final_answer": final_answer,
        "combined_citations": [
            {
                "citation_content": citation.citation_content,
                "page": citation.page,
                "file_name": citation.file_name,
                "file_path": citation.file_path,
            }
            for citation in combined_citations
        ],
    }

    # Invoke the LLM with the prompt
    result = citation_adder.invoke(input_data)

    state["final_answer_with_citations"] = result.final_answer


    

## WEB ANSWER TEMPLATE
web_generator_prompt = ChatPromptTemplate.from_template(
     """
You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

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
    try:
        question_group_id = state.get("question_group_id", 1)
    except:
        question_group_id = 1
        
    # log_message("---GENERATE---",f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]

    log_message(f"web_documents: {documents}", f"question_group{question_group_id}")
    answer: str = rag_chain_web.invoke({"context": documents, "question": question})
    log_message(
        f"-------FINAL ANSWER GENERATION--------\n------ {answer}",
        f"question_group{question_group_id}",
    )
    
    if (state["path_decided"] == "web"):
        
        return {
            "documents": documents,
            "question": question,
            "final_answer": answer,
            "messages": [AIMessage(role="Chatbot", content=answer)],
            }
    
    return {"documents": documents, "question": question, "answer": answer}
