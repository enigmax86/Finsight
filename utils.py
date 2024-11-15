from langgraph.graph.graph import CompiledGraph
from langchain_core.runnables.graph import MermaidDrawMethod


def visualize_workflow(graph: CompiledGraph, filename="graph.png"):
    img = graph.get_graph(xray=True).draw_mermaid_png(
        draw_method=MermaidDrawMethod.API,
    )

    with open(filename, "wb") as f:
        f.write(img)

def log_message(message,file_name="pipeline_log"):
    # Ensure the message is a string before writing
    if not isinstance(message, str):
        message = str(message)
    
    with open(f"logs/{file_name}.txt", "a") as log_file:
        log_file.write(message + "\n")

