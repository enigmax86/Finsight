from langchain_openai import ChatOpenAI
import anthropic
import instructor
import os

os.environ['ANTHROPIC_API_KEY'] = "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"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
client = instructor.from_anthropic(anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")))
