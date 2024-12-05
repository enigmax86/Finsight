from datetime import datetime
import config
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.config import RunnableConfig
# from workflows.repeater_with_HITL import repeater_with_HITL as app
from workflows.kpi import kpi_workflow
import sys


initial_input = {
    "question": "What was the revenue of google in 2022 ?",
    "analyses_to_be_done" : ["SWOT analysis"],
    "analysis_companies_by_year" : [{"company_name": "alphabet", "filing_year" : "2022", }]
}

res = kpi_workflow.invoke(initial_input)

print(res)

print(f"\nFinal Answer : {res}\n")

