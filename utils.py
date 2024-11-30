import aiohttp
import asyncio
from datetime import datetime, timezone

from langgraph.graph.graph import CompiledGraph
from langchain_core.runnables.graph import MermaidDrawMethod

import config


def visualize_workflow(graph: CompiledGraph, filename="graph.png"):
    img = graph.get_graph(xray=True).draw_mermaid_png(
        draw_method=MermaidDrawMethod.API,
    )

    with open(filename, "wb") as f:
        f.write(img)


async def _send_log(message, component="main"):
    async with aiohttp.ClientSession() as session:
        log_data = {
            "message": message,
            "level": "INFO",
            "component": component,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            async with session.post(
                "http://localhost:8000/log", json=log_data
            ) as response:
                return await response.json()
        except Exception as e:
            print(f"Failed to send log: {str(e)}")


def log_message(message, component="main"):
    if config.LOG_FILE_NAME == "stdout":
        print(message)
    elif config.LOG_FILE_NAME == "server":
        # Run the async function
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_send_log(message, component))
        finally:
            loop.close()
    else:
        with open(f"logs/{config.LOG_FILE_NAME}", "a") as log_file:
            log_file.write(message + "\n")

from functools import lru_cache

####
# Internal facing functions for exact 

@lru_cache
def get_from_analysts(name,lst):
    for analyst in lst:
        if analyst.role == name:
            return analyst
    return None
@lru_cache
def get_from_tools(name,lst):
    for tool in lst:
        if tool.tool_name == name:
            return tool
    return None

## check semantic similarity with roles
def get_closest_from_analysts(name, lst):
    """TODO: perhaps just do a soft search over roles"""
    return 
