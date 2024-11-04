import logging
import os
from dotenv import load_dotenv

import pathway as pw
from pathway.udfs import DiskCache, ExponentialBackoffRetryStrategy
from pathway.xpacks.llm import embedders, parsers, prompts, llms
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
    # verbose=True,
)
parser = parsers.OpenParse(
    table_args={
        "parsing_algorithm": "llm",
        "llm": vision_llm,
        "prompt": prompts.DEFAULT_MD_TABLE_PARSE_PROMPT,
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
