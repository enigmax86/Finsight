# Import necessary modules
from langgraph.graph import END, StateGraph, START
import uuid
from langgraph.types import Send
import state, nodes, edges
from utils import log_message
from nodes.question_decomposer import question_combiner_v2, question_decomposer_v3
from ._10_with_doc_relevance_and_answer_grader import with_doc_relevance

# Recursive function to build a question tree (unchanged)
def build_question_tree(question, depth=0, max_depth=3, is_root=True):
    if depth > max_depth:
        return question  # Leaf node: return the question itself
    
    subquestions = question_decomposer_v3.invoke({"question": question}).decomposed_questions

    if not subquestions or subquestions[0] == question:
        return question  # Leaf node: return the question itself

    tree = {}
    for subquestion in subquestions:
        child_tree = build_question_tree(subquestion, depth + 1, max_depth, is_root=False)
        tree[subquestion] = child_tree

    return {question: tree} if is_root else tree


# Recursive function to compute answers for a tree (unchanged)
def answer_tree(tree):
    stack = [(tree, {})]  # Stack to hold nodes and their answers
    answers = {}          # Final mapping of questions to answers

    while stack:
        current_tree, subtree_answers = stack.pop()
        
        if isinstance(current_tree, str):  # Leaf node
            question_group_id = str(uuid.uuid4())
            answer = with_doc_relevance.invoke(
                {"question": current_tree, "question_group_id": question_group_id}
            )["answer"]
            subtree_answers[current_tree] = answer
            answers.update(subtree_answers)
        else:  # Non-leaf node
            parent_question = list(current_tree.keys())[0]
            child_subtrees = current_tree[parent_question]
            child_question_answers = []

            for subquestion, child_tree in child_subtrees.items():
                stack.append((child_tree, {}))
                child_question_answers.append({"question": subquestion, "answer": ""})

            child_questions_answers = "\n".join(
                [f"{child['question']}: {child['answer']}" for child in child_question_answers]
            )
            updated_parent_question = question_combiner_v2.invoke(
                {
                    "original_question": parent_question,
                    "child_questions_answers": child_questions_answers,
                }
            ).combined_question

            answers[updated_parent_question] = f"Answer for updated question: '{updated_parent_question}'"

    return answers



# Graph Node Definitions (modified to include layer-specific subtree nodes)
def tree_node(state: state.OverallState):
    question = state["question"]
    tree = build_question_tree(question, 0, 3)
    return {"question_tree": tree}


def subtree_rag_layer1(state: state.OverallState):
    subtree = state["subtree"]
    _, answers = answer_tree(subtree)
    return {"subtree_answers": answers}


def subtree_rag_layer2(state: state.OverallState):
    subtree = state["subtree"]
    _, answers = answer_tree(subtree)
    return {"subtree_answers": answers}


def subtree_rag_layer3(state: state.OverallState):
    subtree = state["subtree"]
    _, answers = answer_tree(subtree)
    return {"subtree_answers": answers}


def combine_answers(state: state.OverallState):
    all_answers = state["all_answers"]
    combined_answer = question_combiner_v2.invoke({"decomposed_answers": all_answers}).combined_answer
    return {"final_answer": combined_answer}


# Graph Construction
graph = StateGraph(state.OverallState)
graph.add_node(nodes.check_safety.__name__, nodes.check_safety)
graph.add_node(tree_node.__name__, tree_node)
graph.add_node(subtree_rag_layer1.__name__, subtree_rag_layer1)
graph.add_node(subtree_rag_layer2.__name__, subtree_rag_layer2)
graph.add_node(subtree_rag_layer3.__name__, subtree_rag_layer3)
graph.add_node(combine_answers.__name__, combine_answers)

# Function to define dynamic fan-out per layer
def send_subtrees_for_processing_layer(state: state.OverallState, layer: int):
    """
    Sends subtrees for processing by routing them to the appropriate layer-specific nodes.
    """
    log_message(f"---Processing Subtrees in Parallel (Layer {layer})---")
    question_tree = state["question_tree"]

    # Route to the corresponding layer-specific node
    target_node = f"subtree_rag_layer{layer}"
    return [
        Send(target_node, {"subtree": {question: subtree}})
        for question, subtree in question_tree.items()
    ]

# Define Graph Edges with Layer-Specific Processing
graph.add_edge(START, nodes.check_safety.__name__)
graph.add_edge(nodes.check_safety.__name__, tree_node.__name__)

# Add dynamic fan-out for each layer
graph.add_conditional_edges(
    tree_node.__name__,
    lambda state: send_subtrees_for_processing_layer(state, 1),
    [subtree_rag_layer1.__name__]
)
graph.add_conditional_edges(
    subtree_rag_layer1.__name__,
    lambda state: send_subtrees_for_processing_layer(state, 2),
    [subtree_rag_layer2.__name__]
)
graph.add_conditional_edges(
    subtree_rag_layer2.__name__,
    lambda state: send_subtrees_for_processing_layer(state, 3),
    [subtree_rag_layer3.__name__]
)

# Combine answers after processing all layers
graph.add_edge(subtree_rag_layer3.__name__, combine_answers.__name__)
graph.add_edge(combine_answers.__name__, END)

# Compile the Workflow
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
final_workflow = graph.compile(checkpointer=memory)
