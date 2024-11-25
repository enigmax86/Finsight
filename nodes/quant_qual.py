from langchain_core.prompts import ChatPromptTemplate
from utils import log_message
from pydantic import BaseModel, Field
from llm import llm

_system_prompt = """
You are an intelligent assistant specialized in analyzing financial documents like 10-K and 10-Q reports. Your task is to decompose user questions into two parts:

1. **Quantitative**: Information that can be extracted from numerical data, tables, charts, or figures in the reports.
2. **Qualitative**: Information that requires interpretation of textual content, such as management discussions, business strategies, or narrative descriptions.

Always return the response in the following format:
Quantitative: <description of the quantitative part>
Qualitative: <description of the qualitative part>

"""


class QuantQuanSchema(BaseModel):
    """
    The schema for decomposing financial questions into quantitative and qualitative parts.
    """

    quantitative_part: str = Field(
        description="The quantitative aspect of the question, which can be searched in tables or numerical data."
    )
    qualitative_part: str = Field(
        description="The qualitative aspect of the question, which requires textual context or interpretation."
    )


# Define the prompt template for processing metadata to JMESPath expressions
qq_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        (
            "human",
            "Decompose the following financial question quantitative: \n {question} ",
        ),
    ]
)

qq_converter = qq_prompt_template | llm.with_structured_output(QuantQuanSchema)
