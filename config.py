from langchain_core.runnables import RunnableConfig
from langchain.callbacks.tracers import ConsoleCallbackHandler

BASE_DATA_DIRECTORY = "MultiData/base_data"

VECTOR_STORE_HOST = "127.0.0.1"
VECTOR_STORE_PORT = 7001
VECTOR_STORE_TIMEOUT = 10

FAST_VECTOR_STORE_HOST = "127.0.0.1"
FAST_VECTOR_STORE_PORT = 7000
FAST_VECTOR_STORE_TIMEOUT = 10
FAST_VECTOR_STORE_DATA_DIR = "MultiData/fast_data"
FAST_VECTOR_STORE_CACHE_DIR = "MultiCache/fast_cache"

SLOW1_VECTOR_STORE_HOST = "127.0.0.1"
SLOW1_VECTOR_STORE_PORT = 7001
SLOW1_VECTOR_STORE_TIMEOUT = 10
SLOW1_VECTOR_STORE_DATA_DIR = "MultiData/server1_data"
SLOW1_VECTOR_STORE_CACHE_DIR = "MultiCache/server1_cache"

SLOW2_VECTOR_STORE_HOST = "127.0.0.1"
SLOW2_VECTOR_STORE_PORT = 7002
SLOW2_VECTOR_STORE_TIMEOUT = 10
SLOW2_VECTOR_STORE_DATA_DIR = "MultiData/server2_data"
SLOW2_VECTOR_STORE_CACHE_DIR = "MultiCache/server2_cache"

MULTI_SERVER_HOST = "127.0.0.1"
MULTI_SERVER_PORT = 8080

# Number of documents to retrieve from the vector store
NUM_DOCS_TO_RETRIEVE = 5

# Number of previous messages to consider for conversational awareness
NUM_PREV_MESSAGES = 5

# Threshold number for docs relevance check to pass
DOCS_RELEVANCE_THRESHOLD = 1

# Number of metrics and charts for post processing
NUM_METRICS = 3
NUM_CHARTS = 5

MAX_HALLUCINATION_RETRIES = 3
MAX_ANSWER_GENERATION_RETRIES = 1

TOKENIZER_CACHE_DIR = "hub/"

CHAIN_DEBUG_CONFIG: RunnableConfig = {"callbacks": [ConsoleCallbackHandler()]}

EVAL_QUERY_BATCH_SIZE = 10

# Set to "stdout" to log to stdout, "server" to send the logs to the server, or a file name to log to a file
LOG_FILE_NAME = "stdout"
