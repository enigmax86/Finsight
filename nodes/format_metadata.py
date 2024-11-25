import json
from typing import Dict

from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

from llm import llm

_system_prompt = """
You are an assistant that takes metadata in the form of a dictionary and converts it into a series of JMESPath expressions that can be used for filtering metadata.

The metadata input is in the form:
{{
    "company_name": "Apple",
    "year": "2022",
}}

You need to generate the corresponding JMESPath expressions that would be used to filter documents based on the metadata fields.

Return the JMESPath expressions as a string according to the exact format below. 
The expressions should be suitable for filtering the metadata keys like 'company_name' and 'year'.

JMESPATH Expression examples : "year == `2022` && company_name == `Alphabet Inc.`"
JMESPATH Expression examples : "year == `2021` || "year == `2022`"
"""

# Define the prompt template for processing metadata to JMESPath expressions
metadata_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        (
            "human",
            "Metadata: {metadata}\nConvert this metadata into JMESPath expressions for filtering.",
        ),
    ]
)

metadata_converter = metadata_prompt_template | llm.with_structured_output(list)

_extract_parent_prompt = """
    1. You are an assistant who knows all about Large scale and small scale parent companies and their sub companies and products. 
    2. From the company name in the metadata provided in the input you need to return the name of the parent company owning that small company or product. 
    3. Make sure to return only the name of the parent company as a word and nothing else . 
    4. Make sure that your output is only 1-2 words containing the name of the parent company. 
    5. Your output should not be a sentence.
"""

extract_parent_template = ChatPromptTemplate.from_messages(
    [
        ("system", _extract_parent_prompt),
        (
            "human",
            "Give the name of the parent company for the company or product mentioned in the metadata: {metadata}.",
        ),
    ]
)

extract_parent = extract_parent_template | llm


def dict_to_escaped_string(input_dict):
    # Convert dictionary to string
    dict_str = json.dumps(input_dict)

    # Add escape sequences before curly braces
    escaped_str = dict_str.replace("{", r"{{").replace("}", r"}}")

    return escaped_str


def convert_metadata_to_jmespath_llm(
    metadata: Dict,
) -> list[str]:  # Not working pretty well ( output format is not always JMESpath)
    """
    Convert the input metadata (dictionary) into JMESPath expressions for filtering.

    Args:
        metadata (Dict): The metadata to be converted.

    Returns:
        list[str]: The list of JMESPath expressions that can be used for filtering.
    """
    metadata_str = dict_to_escaped_string(metadata)
    log_message(metadata)
    result = metadata_converter.invoke({"metadata": metadata_str})
    log_message("---FORMATTED METADATA : ", result)

    return result


# def company_to_parent(metadata: dict) -> dict:
#     parent = extract_parent.invoke({"metadata": metadata})
#     metadata["company_name"] = parent.content
#     return metadata


def convert_metadata_to_jmespath(metadata: dict[str, str | list[str]], metadata_filters: list[str] = None) -> str:
    # metadata = company_to_parent(metadata)
    jmespath_parts = []

    # Default to all keys if no filters are provided
    if metadata_filters is None:
        metadata_filters = metadata.keys()

    for key, value in metadata.items():
        if key not in metadata_filters:
            continue  # Skip keys not in the metadata_filters list
        
        if value is None:
            continue
        elif isinstance(value, list):
            if key == "company_name":
                for item in value:
                    item = item.lower()
                    if item.endswith(" inc."):
                        item = item[:-5]
                    elif item.endswith(" inc"):
                        item = item[:-4]
                    jmespath_parts.append(f"contains({key}, `{item.lower()}`)")
            else:
                for item in value:
                    jmespath_parts.append(f"contains({key}, `{item.lower()}`)")
        else:
            value = value.lower()
            if key == "company_name":
                if value.endswith("inc."):
                    value = value[:-5]
                elif value.endswith("inc"):
                    value = value[:-4]
            jmespath_parts.append(f"{key} == `{value}`")

    return " && ".join(jmespath_parts)

