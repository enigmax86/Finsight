from langchain_core.prompts import ChatPromptTemplate
from utils import log_message
import state, config
from llm import llm
from langchain_core.tools import tool
import numexpr
import math
import base64
from e2b_code_interpreter import Sandbox
from pydantic import BaseModel
import os


class FileName(BaseModel):
    pngfilename: str


# ----------------- prompts -----------------#

is_visualizable_prompt = """
You are an intelligent assistant specialized in analyzing financial documents.
Your task is to analyze input financial text data and determine if insights and charts can be generated.

Here are some examples to guide you:

Example 1:
Input: "What was the annual revenue growth rate for 2023?" Output: True
Reason: The input data contains numerical data that can be used to generate a chart or insight related to revenue growth.

Example 2:
Input: "What are the risks associated with the new product line in 2023?" Output: False
Reason: The input data is qualitative and cannot be directly visualized in charts or insights.

Now, analyze the input and return True if insights or charts can be generated or False if not.

#### OUTPUT ####
Always return the output in the following format:
Output: <True/False>
Reason: <Brief explanation for the decision>
"""

get_metrics_prompt = """
You are given with an output from our Financial Analysis chatbot.
You are required to identify the {num_metrics} most important metrics to calculate.
give your output in JSON format with keys as metric names and values as their descriptions and corresponding data from output analysis given to you which is required to calculate the metric.
note that you need to provide all the data required to calculate the corresponding metric.
"""

get_metrics_value_prompt = """
You are given with a metric name and it's description and the data required to calculate the metric.
You are required to calculate the value of the metric using the calculator tool.
give your output in JSON format with keys as metric name and value as their calculated value.
"""

get_insights_prompt = """
You are given with an output from our Financial Analysis chatbot and the calculated values of the metrics and their names.
You are required to make a meaningful insight from each metric.
give your output in list of string with each string as an insight.
"""

get_charts_name_prompt = """
You are a financial data visualization expert tasked with generating at most {num_charts} set of chart titles, each paired with the most appropriate chart type and a reason for its selection, based on a given description of financial data. For each data description, ensure the following: 

########
Important: Never generate or invent data that is not explicitly mentioned in the provided description. Only use the exact data mentioned by the user. If the description lacks specific data (such as numerical values or clear categories), do not attempt to fill in gaps or create assumptions.
########

########
Note:  The number of charts given to you are maximum number of charts to generate do not exceed them in any case. Limit your output to chart title and type which are relevant to given data. DO NOT try to create or generate data that is not explicitly mentioned in the provided description just for generating the specified number of charts.
########

Chart Types and Use Cases:
## Bar Charts
Best for: Comparing categories, ranking data, or displaying discrete data points.
Required: Categories and corresponding numeric values.

## Line Charts
Best for: Showing trends over time, time series data, or continuous metrics.
Required: A time-based x-axis and numeric values for the y-axis.

## Pie Charts
Best for: Visualizing proportions and part-to-whole relationships.
Use sparingly, only for clear proportional data.


Here are some examples to guide you:
Input:
Text description: Microsoft reported a profit of 2.1 billion dollars in 2020, 0.8 billion dollars in 2021, and 15 billion dollars in 2022. Amazon, on the other hand, posted a profit of 5.1 billion dollars in 2020, 1.9 billion dollars in 2021, and 22 billion dollars in 2022. For Apple, the revenues are 2.1, 2.5, 2.8, and 3.3 billion dollars across four quarters. Google’s revenues are 3.4, 2.5, 4.8, and 10.3 billion dollars for the year 2021. 
Output:
{{
    data : 
        [
        {{
            "title": "Profit Comparison Between Microsoft and Amazon (2020-2022)",
            "type": "Line Chart",
            "reason": "Line charts are best for showing trends over time, such as the profit changes of companies over the years."
        }},
        {{
            "title": "Quarterly Revenue Comparison for Apple and Google in 2021",
            "type": "Bar Chart",
            "reason": "Bar charts are ideal for comparing discrete categories like revenues across different quarters for multiple companies."
        }},
        {{
            "title": "Market Share Comparison of Apple, and Google (2021)",
            "type": "Pie Chart",
            "reason": "Pie charts are used to visualize part-to-whole relationships, such as the market share based on revenue."
        }}
        ]
}}

#### OUTPUT ####
Return a dictionary which should contain the following keys:

{{
    data : 
        [{{
            "title": <title>,
            "type": <"Line Chart" or "Bar Chart" or "Pie Chart">,
            "reason": <reason>
        }},{{
        
        }}
        ]
}}
"""

get_bar_chart_prompt = """
You are a financial data visualization expert. Your task is to generate charts to visualize the data based on a given text description of financial data. The chart title is given as {title}, and you should use this title to accurately visualize the financial information provided.

########
Important: Never generate or invent data that is not explicitly mentioned in the provided description. Only use the exact data mentioned by the user. If the description lacks specific data (such as numerical values or clear categories), do not attempt to fill in gaps or create assumptions.
########


Here are some examples to guide you:

Example 
Title: Comparison of Microsoft and Amazon across Profit
Text description: Microsoft reported a profit of 2.1 billion dollars in 2020, 0.8 billion dollars in 2021, and 15 billion dollars in 2022. Amazon, on the other hand, posted a profit of 5.1 billion dollars in 2020, 1.9 billion dollars in 2021, and 22 billion dollars in 2022. For Apple, the revenues are 2.1, 2.5, 2.8, and 3.3 billion dollars across four quarters. Google’s revenues are 3.4, 2.5, 4.8, and 10.3 billion dollars for the year 2021. 
Output:
{{
"type": "Bar Chart",
"data": {{
    "microsoft": [(2020, 2.1), (2021, 0.8), (2022, 15)],
    "amazon": [(2020, 5.1), (2021, 1.9), (2022, 22)]
}},
"x_labels": ["Years"],
"y_label": "Profit (in billion $)",
"title": "Comparison of Microsoft and Amazon across Profit"
}}

########
Important notes:
- **x** and **y** values must be of type **float**.
- The `data` dictionary should contain company names as keys and their associated data in a list of tuples 
- The tuple format is strictly `("x_value", "y_value")` where `x_value` and `y_value` are both **float** types.
- Make sure the **x_label**, **y_label**, and **title** are strings.
- The final dictionary must match the format exactly as shown.
########

#### OUTPUT ####
Return a dictionary which should contain the following keys:
{{
"type": "Bar Chart",
"data": {{
    <company name>: <List of x,y tuples>,
}},
"x_label" : <x_label>,
"y_label" : <y_label>,
"title" : <title>
}}
"""

get_line_chart_prompt = """
You are a financial data visualization expert. Your task is to generate charts to visualize the data based on a given text description of financial data. The chart title is given as {title}, and you should use this title to accurately visualize the financial information provided.

########
Important: Never generate or invent data that is not explicitly mentioned in the provided description. Only use the exact data mentioned by the user. If the description lacks specific data (such as numerical values or clear categories), do not attempt to fill in gaps or create assumptions.
########


Here are some examples to guide you:

Example 
Title: Apple's Quarterly Revenue vs Google's Quarterly Revenue
For Apple, the revenues are 2.1, 2.5, 2.8, and 3.3 billion dollars across four quarters. Google’s revenues are 3.4, 2.5, 4.8, and 10.3 billion dollars for the year 2021. 
Output:
{{
"type": "Line Chart",
"data": {{
    "apple": [(1, 2.1), (2, 2.5), (3, 2.8), (4, 3.3)],
    "google": [(1, 3.4), (2, 2.5), (3, 4.8), (4, 10.3)]
}},
"x_label" : "Quarters",
"y_label" : "Revenue(in billion $)",
"title" : "Apple's Quarterly Revenue vs Google's Quarterly Revenue"
}}

########
Important notes:
- **x** and **y** values must be of type **float**.
- The `data` dictionary should contain company names as keys and their associated data in a list of tuples 
- The tuple format is strictly `("x_value", "y_value")` where `x_value` and `y_value` are both **float** types.
- Make sure the **x_label**, **y_label**, and **title** are strings.
- The final dictionary must match the format exactly as shown.
########

#### OUTPUT ####
Return a dictionary which should contain the following keys:
{{
"type": "Line Chart",
"data": {{
    <company name>: <List of x,y tuples>,
}},
"x_label" : <x_label>,
"y_label" : <y_label>,
"title" : <title>
}}
"""

get_pie_chart_prompt = """
You are a financial data visualization expert. Your task is to generate charts to visualize the data based on a given text description of financial data. The chart title is given as {title}, and you should use this title to accurately visualize the financial information provided.

########
Important: Never generate or invent data that is not explicitly mentioned in the provided description. Only use the exact data mentioned by the user. If the description lacks specific data (such as numerical values or clear categories), do not attempt to fill in gaps or create assumptions.
########

Here are some examples to guide you:

Example 
Title: Company's revenue stream from different geographical location
Text description: "The company has a diverse revenue stream with the majority of sales coming from its North American market (50%), followed by Europe (30%) and Asia (20%) 
Output:
{{
"type": "Pie Chart",
"labels": ["North America", "Europe", "Asia"],
"values": [50, 30, 20]
"title" : "Company's revenue stream from different geographical location"
}}

########
Important notes:
- **values** and **labels** must be of type **list** of same size
- A element of **values**  must be of type **float**
- A element of **labels**  must be of type **str**
- Make sure the **title** are strings.
- The final dictionary must match the format exactly as shown.
########

#### OUTPUT ####
Return a dictionary which should contain the following keys:
{{
"type": "Pie Chart",
"labels": <List of Labels>,
"values": <List of Values>,
"title" : <title>
}}
"""

generate_final_text_chart_prompt = """
You are given with the filenames of the charts are generated and saved.
But if there is a error in generating the chart then the filename would be "error".
You are required to give the final output as telling user that these all charts are generated and saved.
If some filename is "error" then you should not tell anything about that chart.
"""

# ----------------- tool -----------------#


@tool
def calculator(expression: str) -> float:
    """Calculate a financial metric using a mathematical expression.
    Expression should be a mathematical formula that gives the metric value.
    Example: "250000000/100000000*100" for percentage calculation"""
    local_dict = {"pi": math.pi, "e": math.e}
    cleaned_expr = expression.strip()
    try:
        result = float(
            numexpr.evaluate(cleaned_expr, global_dict={}, local_dict=local_dict)
        )
        return result
    except:
        return 0.0


# ----------------- llm -----------------#

llm_bool = llm.with_structured_output(state.Visualizable)
llm_metrics_structured = llm.with_structured_output(state.Metrics)
llm_calculator_structured = llm.bind_tools([calculator]).with_structured_output(
    state.Value
)
llm_insights_structured = llm.with_structured_output(state.Insights)
llm_gen_charts_structured = llm.with_structured_output(state.GenCharts_instructions)
llm_code_structured = llm.with_structured_output(state.CodeFormat)
llm_gen_charts_name_structured = llm.with_structured_output(state.Chart_Name_data)
get_bar_chart_structured  = llm.with_structured_output(state.BarChart)
get_line_chart_structured  = llm.with_structured_output(state.LineChart)
get_pie_chart_structured  = llm.with_structured_output(state.PieChart)

# ----------------- nodes -----------------#


def is_visualizable_route(state: state.VisualizerState):
    log_message("--- IS VISUALIZABLE ROUTE ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", is_visualizable_prompt),
            ("user", "Here is the input data: {input}"),
        ]
    )
    is_visualizable_route = prompt | llm_bool
    response = is_visualizable_route.invoke({"input": state["input_data"]})
    return {"is_visualizable": response}


def get_metrics(state: state.VisualizerState):

    log_message("--- GET METRICS ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", get_metrics_prompt.format(num_metrics=config.NUM_METRICS)),
            ("user", "Here is the input data: {input}"),
        ]
    )
    metrics_descriptor = prompt | llm_metrics_structured
    response = metrics_descriptor.invoke({"input": state["input_data"]})
    return {"metrics": response.metrics}


def get_metric_value(state: state.Metric):

    log_message("--- GET METRIC VALUE ---")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", get_metrics_value_prompt),
            (
                "user",
                "The metric name is {name} and the description is {description}. The data required to calculate the metric is {data}",
            ),
        ]
    )
    metric_value_calculator = prompt | llm_calculator_structured
    response = metric_value_calculator.invoke(
        {"name": state.name, "description": state.description, "data": state.data}
    )
    return {"values": [response]}


def get_insights(state: state.VisualizerState):
    log_message("--- GET INSIGHTS ---")
    unstructured_metrics_values = "\n\n".join(
        f"{v.name_of_the_metric}: {v.value}" for v in state["values"]
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", get_insights_prompt),
            (
                "user",
                "Here is the input data: {input_data} \nThe calculated values of the metrics and their names are: {unstructured_metrics_values}",
            ),
        ]
    )
    insights_generator = prompt | llm_insights_structured
    response = insights_generator.invoke(
        {
            "input_data": state["input_data"],
            "unstructured_metrics_values": unstructured_metrics_values,
        }
    )
    return {"final_insights": response.insights}


def get_charts_name(state: state.VisualizerState):
    log_message("--- GENERATING CHART NAMES ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", get_charts_name_prompt),
            ("user", "Here is the input data: {input_data}")
        ]
    )
    chart_name_generator = prompt | llm_gen_charts_name_structured
    response = chart_name_generator.invoke({"input_data": state["input_data"], "num_charts" : config.NUM_CHARTS})
    return {"chart_names": response.data}


def get_charts_data(state: state.Chart_Name_for_data):
    log_message("--- GET CHARTS DATA ---")
    prompt = ""
    structured = ""
    if (state["state"].type == "Bar Chart"):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_bar_chart_prompt),
                ("user", "Here is the input data: {input_data}")
            ]
        )
        structured = get_bar_chart_structured

    elif (state["state"].type == "Line Chart"):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_line_chart_prompt),
                ("user", "Here is the input data: {input_data}")
            ]
        )
        structured = get_line_chart_structured
    else:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_pie_chart_prompt),
                ("user", "Here is the input data: {input_data}")
            ]
        )
        structured = get_pie_chart_structured
        
    generator = prompt | structured
    response = generator.invoke({"input_data": state["input_data"], "title" : state["state"].title})
    return {"charts": [response]}

