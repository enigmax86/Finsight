from langgraph.graph import END, StateGraph, START
import uuid
from langgraph.types import Send

import state, nodes, edges
from utils import log_message
from nodes.question_decomposer import question_decomposer_v3
from ._10_with_doc_relevance_and_answer_grader import with_doc_relevance
from nodes.question_decomposer import question_combiner_v2


def build_question_tree(question, depth=0, max_depth=3,is_root=True):
    
    if depth > max_depth:
        return question  # Leaf node: return the question itself
    
    subquestions = question_decomposer_v3.invoke({"question": question}).decomposed_questions

    # Base case: Stop if the subquestion list is empty or redundant
    if not subquestions or subquestions[0] == question:
        return question  # Leaf node: return the question itself

    # Recursive case: Build a tree for each subquestion
    tree = {}
    for subquestion in subquestions:
        child_tree = build_question_tree(subquestion, depth + 1, max_depth, is_root=False)

        # If the child is a leaf, include it as a value directly
        if isinstance(child_tree, str):
            tree[subquestion] = child_tree
        else:
            tree[subquestion] = child_tree

    # Wrap the entire tree under the original question if this is the root
    return {question: tree} if is_root else tree

def tree_node(state:state.OverallState):
    question=state['question']
    tree=build_question_tree(question,0,3)

    return {
        "question_tree":tree
    }

def answer_node(state:state.OverallState):
    question_tree=state['question_tree']
    final_question,_=answer_tree(question_tree)
    question_group_id = str(uuid.uuid4())

    
        
    
    answer=with_doc_relevance.invoke(
        {
            "question": final_question,
            "question_group_id": question_group_id,
        }
            )["answer"]
    
    return{
        "final_answer":answer
    }

def answer_tree(tree):
    
    if isinstance(tree, str):
        question_group_id = str(uuid.uuid4())

        
        
        answer = with_doc_relevance.invoke(
        {
            "question": tree,
            "question_group_id": question_group_id,
        }
            )["answer"]
        
        return tree, {tree: answer}  # Return the question and answer mapping

    subtree_answers = {}  # Collect answers for all subtrees
    child_question_answers = []  # List of child question-answer dictionaries

    for question, subtree in tree.items():
        updated_question, subtree_map = answer_tree(subtree)  # Recursively process subtree
        subtree_answers.update(subtree_map)  # Add subtree answers to global mapping
        child_question_answers.append({"question": updated_question, "answer": subtree_map[updated_question]})

    
    original_question = list(tree.keys())[0]
    child_questions_answers = "\n".join(
        [f"{child['question']}: {child['answer']}" for child in child_question_answers]
    )
    updated_parent_question = question_combiner_v2.invoke(
        {
            "original_question": original_question,
            "child_questions_answers": child_questions_answers,
        }
    )

    parent_answer = f"Answer for updated question: '{updated_parent_question}'"
    subtree_answers[updated_parent_question] = parent_answer

    return updated_parent_question, subtree_answers
# fmt: off
graph = StateGraph(state.OverallState)
graph.add_node(nodes.check_safety.__name__, nodes.check_safety)

graph.add_node(nodes.ask_clarifying_questions.__name__,nodes.ask_clarifying_questions)
graph.add_node(nodes.refine_query.__name__,nodes.refine_query)
graph.add_node(tree_node.__name__,tree_node)
graph.add_node(answer_node.__name__,answer_node)

graph.add_edge(START, nodes.check_safety.__name__)
graph.add_conditional_edges(
    nodes.check_safety.__name__,
    edges.query_modified_or_not,
    {
        nodes.ask_clarifying_questions.__name__:nodes.ask_clarifying_questions.__name__,
        END:END
    }
)
graph.add_conditional_edges(
        nodes.ask_clarifying_questions.__name__,
        edges.refine_query_or_not,
        {
            tree_node.__name__:tree_node.__name__,
            nodes.refine_query.__name__:nodes.refine_query.__name__
        }
)
graph.add_edge(nodes.refine_query.__name__,tree_node.__name__)
graph.add_edge(tree_node.__name__, answer_node.__name__) # type: ignore
graph.add_edge(answer_node.__name__, END)

# fmt: on
# Set up memory
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
final_workflow = graph.compile(
    checkpointer=memory, interrupt_before=[nodes.refine_query.__name__]
)

# # Set up visualization workflow
# visualization_agent = StateGraph(state.VisualizerState)
# visualization_agent.add_node("is_visualizable_route", nodes.is_visualizable_route.__name__)
# visualization_agent.add_node("get_metrics", nodes.get_metrics.__name__)
# visualization_agent.add_node("get_metric_value", nodes.get_metric_value.__name__)
# visualization_agent.add_node("get_insights", nodes.get_insights.__name__)
# visualization_agent.add_node("get_charts_desc", nodes.get_charts_desc.__name__)
# visualization_agent.add_node("generate_chart_code_and_save", nodes.generate_chart_code_and_save.__name__)
# visualization_agent.add_node("charts_final_output", nodes.charts_final_output.__name__)
# visualization_agent.add_edge(START, "is_visualizable_route")
# visualization_agent.add_conditional_edges("is_visualizable_route", edges.YorN__parallel, {"get_metrics" : "get_metrics", "get_charts_desc" : "get_charts_desc", "END" : END})
# visualization_agent.add_conditional_edges("get_metrics", edges.get_metrics__parallel, ["get_metric_value"])
# visualization_agent.add_conditional_edges("get_charts_desc", edges.get_charts__parallel, ["generate_chart_code_and_save"])

# visualization_agent.add_edge("get_metric_value", "get_insights")
# visualization_agent.add_edge("generate_chart_code_and_save", "charts_final_output")
# visualization_agent.add_edge("get_insights", END)
# visualization_agent.add_edge("charts_final_output", END)

# visual_workflow = visualization_agent.compile()