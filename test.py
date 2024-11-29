from dotenv import load_dotenv
import os

load_dotenv()

from workflows.repeater import repeater 

res=repeater.invoke({
    'question':'In fiscal year 2023, what was the net cash provided by operating activities for Electronic Arts (EA)? Additionally, how much did EA spend on research and development in fiscal year 2023 according to their financial 10-K documents and reports'
})

print(res)