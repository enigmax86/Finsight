from pathway.xpacks.llm.document_store import DocumentStore
from pathway.xpacks.llm.servers import DocumentStoreServer
from pathway.stdlib.indexing import BruteForceKnnFactory
from pathway.udfs import DiskCache
from pathway.xpacks.llm import embedders
import pathway as pw
from dotenv import load_dotenv
import config
from langchain_core.documents import Document

load_dotenv()

# Initialize Embedder and KNN Index
embedder = embedders.OpenAIEmbedder(
    cache_strategy=DiskCache()
)

knn_index = BruteForceKnnFactory(
    reserved_space=1000,
    embedder=embedder,
    metric=pw.engine.BruteForceKnnMetricKind.COS,
    dimensions=1536,
)

# Define schema to match JSON structure
class InputSchema(pw.Schema):
    record_id: str
    query: str
    answer: str


# Read JSON Lines file
folder = pw.io.fs.read(
    path="data2/",
    format="json", 
    schema=InputSchema, 
)

docs = folder.select(
    data=pw.this.query + "########" + pw.this.answer,
    _metadata={"is_cache":"True"},
    **folder,
)

class ParseUtf8(pw.UDF):
 

    def __wrapped__(self, contents: bytes) -> list[tuple[str, dict]]:
        question=contents.split('########')[0]
        answer=contents.split('########')[1]
        
        docs: list[tuple[str, dict]] = [(question, {"answer":answer})]
        #docs: list[tuple[str, dict]] = [(contents, {})]
        return docs

    def __call__(self, contents: pw.ColumnExpression, **kwargs) -> pw.ColumnExpression:
        
        return super().__call__(contents, **kwargs)

parser=ParseUtf8()

# Initialize the DocumentStore
vector_store = DocumentStore(
    docs,
    retriever_factory=knn_index,
    parser=parser, 
    splitter=None,
)

# Run the server
server = DocumentStoreServer(
    host=config.CACHE_STORE_HOST,
    port=config.CACHE_STORE_PORT,
    document_store=vector_store,
)
server.run()



