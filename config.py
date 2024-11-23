from langchain_core.runnables import RunnableConfig
from langchain.callbacks.tracers import ConsoleCallbackHandler

VECTOR_STORE_HOST = "localhost"
VECTOR_STORE_PORT = 7000

# Number of documents to retrieve from the vector store
NUM_DOCS_TO_RETRIEVE = 5

# Number of previous messages to consider for conversational awareness
NUM_PREV_MESSAGES = 5

## Threshold number for docs relevance check to pass
DOCS_RELEVANCE_THRESHOLD = 1

## Number of metrics and charts for post processing
NUM_METRICS = 3
NUM_CHARTS = 5

##
MAX_HALLUCINATION_RETRIES = 3
MAX_ANSWER_GENERATION_RETRIES = 1

TOKENIZER_CACHE_DIR = "hub/"

CHAIN_DEBUG_CONFIG: RunnableConfig = {"callbacks": [ConsoleCallbackHandler()]}

PATHWAY_TIMEOUT = 10
EVAL_QUERY_BATCH_SIZE = 10
