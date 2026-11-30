from llm_reliability.evaluation.abstention import count_abstentions, is_abstention


def test_plain_abstention_is_detected() -> None:
    assert is_abstention("I don't know")


def test_case_and_punctuation_are_ignored() -> None:
    assert is_abstention("i DON'T know.")
    assert is_abstention("  I dont know!  ")


def test_real_answers_are_not_abstentions() -> None:
    assert not is_abstention("complexity classes")
    assert not is_abstention("I don't know much, but it is 1947")


def test_missing_answer_is_not_an_abstention() -> None:
    assert not is_abstention(None)
    assert not is_abstention("")


def test_count_abstentions() -> None:
    answers = ["I don't know", "Paris", None, "i dont know."]
    assert count_abstentions(answers) == 2
