from dotenv import load_dotenv

load_dotenv()

from bombay76.workflows.naive_rag import naive_rag

res = naive_rag.invoke({"question": "What is the revenue of Apple?"})
print(res["generation"])
