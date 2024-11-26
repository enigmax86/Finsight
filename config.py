from langchain_core.runnables import RunnableConfig
from langchain.callbacks.tracers import ConsoleCallbackHandler

VECTOR_STORE_HOST = "127.0.0.1"
VECTOR_STORE_PORT = 7000
VECTOR_STORE_TIMEOUT = 10

# Number of documents to retrieve from the vector store
NUM_DOCS_TO_RETRIEVE = 5

# Number of previous messages to consider for conversational awareness
NUM_PREV_MESSAGES = 5

# Threshold number for docs relevance check to pass
DOCS_RELEVANCE_THRESHOLD = 1

# Number of metrics and charts for post processing
NUM_METRICS = 3
NUM_CHARTS = 5

# Max retries for different nodes
MAX_DOC_GRADING_RETRIES = 3
MAX_METADATA_FILTERING_RETRIES = 3
MAX_HALLUCINATION_RETRIES = 3
MAX_ANSWER_GENERATION_RETRIES = 1

# Max number of personas to create
MAX_PERSONAS_GENERATED = 4
MAX_QUESTIONS_GENERATED_BY_EACH_PERSONA = 3

TOKENIZER_CACHE_DIR = "hub/"

CHAIN_DEBUG_CONFIG: RunnableConfig = {"callbacks": [ConsoleCallbackHandler()]}

EVAL_QUERY_BATCH_SIZE = 10

# Set to "stdout" to log to stdout, "server" to send the logs to the server, or a file name to log to a file
<<<<<<< HEAD
LOG_FILE_NAME = "pipeline_logs.txt"
=======
LOG_FILE_NAME = "temp.txt"
>>>>>>> 35caabbc2c23e04e188c6a7cdf06a7ebddb3fbec

WORKFLOW_SETTINGS = {
    "query_expansion": True,
    "metadata_filtering": False,
    "assess_metadata_filters": False,
    "reranking": False,
    "grade_documents": True,
    "assess_graded_documents": True,
    "rewrite_with_hyde": True,
    "check_hallucination": True,
    "hallucination_checker": "llm",  # "hhem"
    "grade_answer": True,
}
