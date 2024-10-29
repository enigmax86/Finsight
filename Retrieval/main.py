from workflows import NaiveRAG
from pprint import pprint
# from nodes import create_retrieval_agent

def main():

    NaiveRAG_workflow = NaiveRAG()
    app = NaiveRAG_workflow.compile()
    
    # Run
    inputs = {"question": "What is the name of the Chapter ? "}
    for output in app.stream(inputs):
        for key, value in output.items():
            pprint(f"Node '{key}':")
        pprint("\n---\n")

    pprint(value)
    pprint(value["generation"])

if __name__ == "__main__":
    main()