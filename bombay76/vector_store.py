import logging
import os
from dotenv import load_dotenv

import pathway as pw
from pathway.udfs import DiskCache, ExponentialBackoffRetryStrategy
from pathway.xpacks.llm import embedders, parsers, llms
from pathway.xpacks.llm.vector_store import VectorStoreServer

from bombay76 import config

os.environ["TESSDATA_PREFIX"] = "/usr/share/tesseract-ocr/4.00/tessdata/"

folder = pw.io.fs.read(
    path="./data/",
    format="binary",
    with_metadata=True,
)

# define the inputs (local folders & files, google drive, sharepoint, ...)
sources = [folder]

# TODO: Change the parser to a custom one according to our needs
vision_llm = llms.OpenAIChat(
    model="gpt-4o-mini",
    cache_strategy=DiskCache(),
    retry_strategy=ExponentialBackoffRetryStrategy(max_retries=4),
    verbose=True,
)
TABLE_PARSE_PROMPT = """Explain the following table row by row, covering each detail precisely.
For each row, include all values and their associated units, measurements, or categories with the appropriate column names.
Begin each row explanation by identifying the row title or label if present. For each of the rows, describe each column with its specific information and unit, and ensure no data is skipped.
Make sure each row is in natural language and not just labels and numbers.
If it is not a table, return 'No table.'."""
parser = parsers.OpenParse(
    table_args={
        "parsing_algorithm": "llm",
        "llm": vision_llm,
        "prompt": TABLE_PARSE_PROMPT,
    },
    parse_images=False,
    cache_strategy=DiskCache(),
)
embedder = embedders.OpenAIEmbedder(cache_strategy=DiskCache())

if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    doc_store = VectorStoreServer(
        *sources,
        embedder=embedder,
        splitter=None,  # OpenParse parser handles the chunking
        parser=parser,
    )
    doc_store.run_server(
        config.VECTOR_STORE_HOST,
        config.VECTOR_STORE_PORT,
        # threaded=True,
        with_cache=True,
    )
