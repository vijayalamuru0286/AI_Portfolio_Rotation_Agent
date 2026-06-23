def rrf_fusion(
    vector_results,
    bm25_results,
    k=60,
):
    """
    Reciprocal Rank Fusion

    score = 1/(k+rank)

    Higher score => better rank.
    """

    fused = {}

    # Vector rankings
    for rank, result in enumerate(
        vector_results,
        start=1,
    ):

        key = (
            result["file_name"],
            result["chunk_id"],
        )

        fused.setdefault(
            key,
            {
                "rrf_score": 0,
                "doc": result,
            },
        )

        fused[key]["rrf_score"] += (
            1 / (k + rank)
        )

    # BM25 rankings
    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):

        key = (
            result["file_name"],
            result["chunk_id"],
        )

        fused.setdefault(
            key,
            {
                "rrf_score": 0,
                "doc": result,
            },
        )

        fused[key]["rrf_score"] += (
            1 / (k + rank)
        )

    ranked = sorted(
        fused.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )

    return [
        item["doc"]
        for item in ranked
    ]