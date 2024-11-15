# from langgraph.constants import Send
# import state, nodes

# def YorN__parallel(state: state.VisualizerState):
#     # if state["is_visualizable"].is_visualizable:
#         return [Send(nodes., {"input_data": state["input_data"]}), Send("get_charts_desc", {"input_data": state["input_data"]})]
#     else:
#         return "END"
    
# def get_metrics__parallel(state: state.VisualizerState):
#     return [Send("get_metric_value", metric) for metric in state["metrics"]]

# def get_charts__parallel(state: state.VisualizerState):
#     return [Send("generate_chart_code_and_save", chart) for chart in state["charts"]]