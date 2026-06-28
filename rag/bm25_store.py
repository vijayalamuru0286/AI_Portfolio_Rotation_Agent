from rank_bm25 import BM25Okapi
import pickle


class BM25Store:

    def __init__(self):

        self.bm25 = None
        self.chunks = []

    def build(self, chunks):

        self.chunks = chunks

        corpus = [
            chunk["text"].lower().split()
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(corpus)

    def save(self, path):

        with open(path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "chunks": self.chunks,
                },
                f,
            )

    def load(self, path):

        with open(path, "rb") as f:

            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]

    def search(
        self,
        query,
        top_k=5,
        ticker=None,
        document_type=None,
    ):

        tokens = query.lower().split()

        candidate_indices = []

        for idx, chunk in enumerate(self.chunks):

            if ticker:

                if chunk["ticker"] != ticker:
                    continue

            if document_type:

                if chunk["document_type"] != document_type:
                    continue

            candidate_indices.append(idx)

        scores = self.bm25.get_scores(tokens)

        filtered_scores = [
            (idx, scores[idx])
            for idx in candidate_indices
        ]

        ranked = sorted(
            filtered_scores,
            key=lambda x: x[1],
            reverse=True,
        )

        results = []

        for idx, score in ranked[:top_k]:

            chunk = self.chunks[idx].copy()

            chunk["bm25_score"] = float(score)

            results.append(chunk)

        return results