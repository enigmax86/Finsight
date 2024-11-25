from langsmith import Client
from langchain_core.output_parsers import StrOutputParser
from utils import log_message
import state
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from llm import llm 


client = Client()
prompt = client.pull_prompt("rlm/rag-prompt")
web_generator_prompt = prompt

# rag_chain = prompt | llm | StrOutputParser()

class Citation(BaseModel):
    """Schema for a single citation."""
    citation_content: str = Field(description="The exact sentence for which citation is being added.")
    page: int = Field(description="Page number of the cited content.")
    file_name: str = Field(description = "Name of the PDF file or document.")
    file_path: str = Field(description="Path of the PDF file or document.")


class GeneratedAnswerOutput(BaseModel):
    """Schema for the structured output of the generate_answer function."""
    main_answer: str = Field(description="The main answer as a single string.")
    citations: list[Citation] = Field(description="A list of citations relevant to the answer.")


# RAG ANSWER TEMPLATE
modified_template = """
You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

**Instructions:**
1. Provide the main answer as a string. 
2. Provide citations as a structured list of dictionaries. Each dictionary should contain:
    - "citation_content": The exact sentence for which citation is being added.
    - "page": Page number of the cited content.
    - "file_name" : Name of the PDF file or document.
    - "file_path": Path of the PDF file or document.
3. Make sure to output citations as None if there is nothing to cite in the answer. 

**Output Format:**
{
  "main_answer": "<Main Answer>",
  "citations": [
    {
      "citation_content": "<The exact sentence for which citation is being added>",
      "page": <Page Number>,
      "file_name" : <Name of the PDF file or document>,
      "file_path": "<Path to the Document>"
    },
    ...
  ]
}

Question: {question}

Context: {context}

Answer:
"""

# TODO : 
## 2. how to have inline citations ( how to uniquely identify citations when combing them in the answer)

prompt.messages[0].prompt.template = modified_template

rag_chain = prompt | llm.with_structured_output(GeneratedAnswerOutput)


def generate_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    Returns structured output.
    """
    question = state["question"]
    documents = state["documents"]

    # Invoke the LLM with the context and question
    result = rag_chain.invoke({"context": documents, "question": question})

    # Parse the structured output
    # structured_output = GeneratedAnswerOutput(**result)
    structured_output = result

    # Save main answer and citations in separate state variables
    state["answer"] = structured_output.main_answer
    state["citations"] = structured_output.citations

    return state


class AnswerWithCitationOutput(BaseModel):
    """Schema for the output with citations."""
    final_answer_with_citations: str = Field(description="The final answer with inline citations and sources.")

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

def final_ans_with_citations(state: state.OverallState):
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

    # Return the structured output
    return result.final_answer_with_citations

    

## WEB ANSWER TEMPLATE
modified_template_2 = """
You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

- Provide clear and concise answers (maximum three sentences).
- Use numbered citations in the text (e.g., [1], [2], etc.) to refer to specific sources in the citation list.
- In the citations list make sure to include the parent document (PDF) title and page number
- At the end of your answer, provide a numbered list of citations, formatted as:
Sources : ( [1] Website Title , website source)

Question: {question}

Context: {context}

Answer: 
"""

web_generator_prompt.messages[0].prompt.template = modified_template_2


rag_chain_web = web_generator_prompt | llm | StrOutputParser()

def generate_web_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    """
    question_group_id = state["question_group_id"]
    # log_message("---GENERATE---",f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]

    log_message(f"web_documents : {documents}", f"question_group{question_group_id}")
    answer: str = rag_chain_web.invoke({"context": documents, "question": question})
    log_message(
        "-------FINAL ANSWER GENERATION--------", f"question_group{question_group_id}"
    )
    log_message("------" + answer, f"question_group{question_group_id}")
    return {"documents": documents, "question": question, "answer": answer}





