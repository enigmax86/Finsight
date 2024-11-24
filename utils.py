from langgraph.graph.graph import CompiledGraph
from langchain_core.runnables.graph import MermaidDrawMethod


def visualize_workflow(graph: CompiledGraph, filename="graph.png"):
    img = graph.get_graph(xray=True).draw_mermaid_png(
        draw_method=MermaidDrawMethod.API,
    )

    with open(filename, "wb") as f:
        f.write(img)


def log_message(message, file_name="pipeline_log"):
    import aiohttp
    import asyncio
    import json
    from datetime import datetime

    async def send_log():
        async with aiohttp.ClientSession() as session:
            log_data = {
                "message": message,
                "level": "INFO",
                "component": file_name if file_name != "pipeline_log" else "main",
                "timestamp": datetime.utcnow().isoformat()
            }
            try:
                async with session.post("http://localhost:8000/log", json=log_data) as response:
                    return await response.json()
            except Exception as e:
                # print(f"Failed to send log: {str(e)}")
                # Fallback to file logging if server is not available
                with open(f"logs/{file_name}.txt", "a") as log_file:
                    log_file.write(message + "\n")

    # Run the async function
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(send_log())
    finally:
        loop.close()
