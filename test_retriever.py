from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore
from rag.retriever import Retriever

embedder = EmbeddingGenerator()

vector_store = QdrantVectorStore(embedding_dimension=384)

retriever = Retriever(
    vector_store=vector_store,
    embedding_generator=embedder,
)

results = retriever.retrieve(
    "What is Zaynich?",    
    top_k=5,
)

for r in results:
    print("=" * 80)
    print(r["ticker"])
    print(r["document_type"])
    print(r["score"])
    print(r["text"][:500])