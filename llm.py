from langchain_openai import ChatOpenAI
import anthropic
import instructor
import os

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

