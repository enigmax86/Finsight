from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
# llm = ChatGroq(model_name="Gemma2-9b-It", temperature=0)
