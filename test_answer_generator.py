from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore
from rag.retriever import Retriever
from rag.answer_generator import AnswerGenerator


embedding_generator = EmbeddingGenerator()

vector_store = QdrantVectorStore(
    embedding_dimension=embedding_generator.embedding_dimension
)

retriever = Retriever(
    embedding_generator=embedding_generator,
    vector_store=vector_store,
)

generator = AnswerGenerator()

question = "what are the different business revenues for Sansera Engineering"
chunks = retriever.retrieve(question)

answer = generator.generate_answer(
    question=question,
    chunks=chunks
)

print("\nQUESTION:", question)
print("ANSWER:", answer)





