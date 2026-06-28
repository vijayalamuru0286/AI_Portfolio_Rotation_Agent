TEST_CASES = [
    {
        "question":
        "What is Zaynich?",

        "expected_answer_contains":[
            "antibiotic",
            "gram-negative",
        ],
    },

    {
        "question":
        "Which company manufactures radar systems?",

        "expected_answer_contains":[
            "Data Patterns",
        ],
    },
]

def evaluate_answer(
    answer,
    expected_terms,
):

    answer = answer.lower()

    hits = sum(
        1
        for term in expected_terms
        if term.lower() in answer
    )

    return hits / len(expected_terms)