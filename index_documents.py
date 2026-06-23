import logging

from rag.indexing_pipeline import IndexingPipeline


logging.basicConfig(
    level=logging.INFO,
    format=
    "%(asctime)s | %(levelname)s | %(message)s",
)

pipeline = IndexingPipeline()


pipeline.index_docs_folder("docs")