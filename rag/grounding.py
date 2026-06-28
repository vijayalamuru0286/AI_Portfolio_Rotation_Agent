from typing import List


class GroundingValidator:

    def __init__(
        self,
        min_score: float = 0.25,
    ):
        self.min_score = min_score

    def is_grounded(
        self,
        chunks: List[dict],
    ) -> bool:

        if not chunks:
            return False

        best_score = chunks[0].get(
            "score",
            0.0,
        )

        return best_score >= self.min_score