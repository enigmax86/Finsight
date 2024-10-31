from langgraph.graph.graph import CompiledGraph
from langchain_core.runnables.graph import MermaidDrawMethod


def visualize_workflow(graph: CompiledGraph, filename="graph.png"):
    img = graph.get_graph(xray=True).draw_mermaid_png(
        draw_method=MermaidDrawMethod.API,
    )

    with open(filename, "wb") as f:
        f.write(img)
