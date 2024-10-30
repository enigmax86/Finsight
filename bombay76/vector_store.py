import logging
import os
from dotenv import load_dotenv

import pathway as pw
from pathway.udfs import DiskCache
from pathway.xpacks.llm import embedders, parsers
from pathway.xpacks.llm.vector_store import VectorStoreServer

from bombay76 import config

os.environ["TESSDATA_PREFIX"] = "/usr/share/tesseract/tessdata/"

folder = pw.io.fs.read(
    path="./data/",
    format="binary",
    with_metadata=True,
)

# define the inputs (local folders & files, google drive, sharepoint, ...)
sources = [folder]
# TODO: Change the parser to a custom one according to our needs
parser = parsers.OpenParse()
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
