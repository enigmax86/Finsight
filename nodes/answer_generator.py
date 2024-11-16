from langsmith import Client
from langchain_core.output_parsers import StrOutputParser
from utils import log_message
import llm, state

client = Client()
prompt = client.pull_prompt("rlm/rag-prompt")
web_generator_prompt = prompt

rag_chain = prompt | llm.llm | StrOutputParser()

modified_template = """
You are an assistant for question-answering tasks, and you can refer to the following pieces of retrieved context to answer the question. Please provide a well-reasoned answer and support it with citations from the context. If you don't know the answer, just say that you don't know.

- Provide clear and concise answers (maximum three sentences).
- Use numbered citations in the text (e.g., [1], [2], etc.) to refer to specific sources in the citation list.
- In the citations list make sure to include the parent document (PDF) title and page number
- At the end of your answer, provide a numbered list of citations, formatted as:
Sources : ( [1] Parent Document Title, path to the document , Page Number )

Make sure to include the actual Title , path , page number and not just this string. 

Question: {question}

Context: {context}

Answer: 
"""

prompt.messages[0].prompt.template = modified_template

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


def generate_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    """
    question_group_id = state["question_group_id"]
    # log_message("---GENERATE---",f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]

    # RAG generation
    answer: str = rag_chain.invoke({"context": documents, "question": question})
    log_message(
        "-------FINAL ANSWER GENERATION--------", f"question_group{question_group_id}"
    )
    log_message("-------" + answer, f"question_group{question_group_id}")
    return {"documents": documents, "question": question, "answer": answer}


rag_chain_web = web_generator_prompt | llm.llm | StrOutputParser()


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
