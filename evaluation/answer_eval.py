NO_ANSWER_TEXT = (
    "I could not find that information"
)


def validate_no_answer(answer):

    return (
        NO_ANSWER_TEXT.lower()
        in answer.lower()
    )


def evaluate_answer(
    answer,
    expected_terms,
):

    answer = answer.lower()

    hits = 0

    for term in expected_terms:

        if term.lower() in answer:
            hits += 1

    return hits / len(expected_terms)