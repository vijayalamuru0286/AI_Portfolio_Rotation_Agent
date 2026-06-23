from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore
from rag.retriever import Retriever


TEST_CASES = [
    {
    "question": "What is Zaynich?",
    "expected_ticker": "WOCKHARDT"
},
{
    "question": "Which company manufactures radar systems?",
    "expected_ticker": "DATAPATTERNS"
},
{
    "question": "Which company works for BrahMos?",
    "expected_ticker": "DATAPATTERNS"
},
{
    "question": "Which company is benefiting from AI infrastructure growth?",
    "expected_ticker": "NETWEB"
},
{
    "question": "Which company is importing QSK78 ?",
    "expected_ticker": "CUMMINS"
},
{
    "question": "Which company is working with DRDO?",
    "expected_ticker": "DATAPATTERNS"
}
]


def evaluate():

    embedding_generator = EmbeddingGenerator()

    vector_store = QdrantVectorStore(
        embedding_dimension=embedding_generator.embedding_dimension
    )

    retriever = Retriever(
        embedding_generator=embedding_generator,
        vector_store=vector_store,
    )

    top1_correct = 0
    top3_correct = 0
    total = len(TEST_CASES)

    print("\n" + "=" * 80)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 80)

    for test in TEST_CASES:

        question = test["question"]
        expected = test["expected_ticker"]

        results = retriever.retrieve(
            query=question,
            top_k=5,
        )

        retrieved_tickers = [
            r["ticker"]
            for r in results
        ]

        print("\n")
        print("-" * 80)
        print(f"Question : {question}")
        print(f"Expected : {expected}")
        print(f"Retrieved: {retrieved_tickers}")

        if retrieved_tickers:

            if retrieved_tickers[0] in expected:
                top1_correct += 1

            if expected in retrieved_tickers[:3]:
                top3_correct += 1

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"Total Questions : {total}")
    print(f"Top-1 Accuracy  : {top1_correct}/{total}")
    print(f"Top-3 Accuracy  : {top3_correct}/{total}")

    vector_store.close()


if __name__ == "__main__":
    evaluate()