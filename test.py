from dotenv import load_dotenv

load_dotenv()

from llm import llm

chain = llm.with_structured_output(bool)
res = chain.invoke("Is America a country?")
print(res)
