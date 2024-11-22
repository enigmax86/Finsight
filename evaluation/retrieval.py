from dotenv import load_dotenv

load_dotenv()

from .evaluators import retrieval as retrieval_evaluators
from .evaluate import evaluate
from . import metrics

########
from langgraph.graph import END, StateGraph, START
import state, nodes

# fmt: off
retriever_only_graph = StateGraph(state.InternalRAGState)
retriever_only_graph.add_node(nodes.retrieve_documents.__name__, nodes.retrieve_documents)

retriever_only_graph.add_edge(START, nodes.retrieve_documents.__name__)
retriever_only_graph.add_edge(nodes.retrieve_documents.__name__, END)
# fmt: on

retriever_only_workflow = retriever_only_graph.compile()

########

# fmt: off
with_metadata_filtering_graph = StateGraph(state.InternalRAGState)
with_metadata_filtering_graph.add_node(nodes.retrieve_documents_with_metadata.__name__, nodes.retrieve_documents_with_metadata)
with_metadata_filtering_graph.add_node(nodes.extract_metadata.__name__, nodes.extract_metadata)

with_metadata_filtering_graph.add_edge(START, nodes.extract_metadata.__name__)
with_metadata_filtering_graph.add_edge(nodes.extract_metadata.__name__, nodes.retrieve_documents_with_metadata.__name__)
with_metadata_filtering_graph.add_edge(nodes.retrieve_documents_with_metadata.__name__ , END)
# fmt: on

with_metadata_filtering_workflow = with_metadata_filtering_graph.compile()

########

# fmt: off
with_doc_relevance_graph = StateGraph(state.InternalRAGState)
with_doc_relevance_graph.add_node(nodes.retrieve_documents.__name__, nodes.retrieve_documents)
with_doc_relevance_graph.add_node(nodes.grade_documents.__name__, nodes.grade_documents)

with_doc_relevance_graph.add_edge(START, nodes.retrieve_documents.__name__)
with_doc_relevance_graph.add_edge(nodes.retrieve_documents.__name__ , nodes.grade_documents.__name__)
with_doc_relevance_graph.add_edge(nodes.grade_documents.__name__, END)
# fmt: on

with_doc_relevance_workflow = with_doc_relevance_graph.compile()

########


if __name__ == "__main__":
    experiment = "retrieval"
    indexer = "openparse"

    for dataset in ["FinQA-Apple+Google-With-Context"]:
        for name, workflow in (
            ("retriever_only", retriever_only_workflow),
            ("with_metadata_filtering", with_metadata_filtering_workflow),
            ("with_doc_relevance", with_doc_relevance_workflow),
            # TODO: add more workflows
        ):
            evaluate(
                experiment_name=f"{experiment}-{name}",
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                evaluators=[
                    retrieval_evaluators.NonLLMContextPrecision(
                        metric=metrics.LevenshteinStringDistance()
                    ),
                ],
                metadata={
                    "indexer": indexer,
                    "distance_metric": "LevenshteinStringDistance",
                },
                dataset_reps=1,
                # max_concurrency=4,  # uncomment for latency experiment
            )
