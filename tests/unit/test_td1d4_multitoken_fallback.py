import json

import pytest

from src.typed_decisions.multitoken_fallback import evaluate_mixed_choice_batch
from src.typed_decisions.types import CODE_ALPHABET, Question


def choice(identifier, *options):
    return Question(identifier, "choice", "Choose a label", options)


def tokenize(text):
    label = text.strip()
    if label.startswith("{"):
        return range(4 + len(json.loads(label)["value"].split()))
    if label in ("red", "blue") or (len(label) == 1 and label in CODE_ALPHABET):
        return [ord(label[0])]
    return [101, 102]


def native_score(question, bindings):
    assert [binding.label for binding in bindings] == list(question.options)
    return {bindings[0].key: 0.25, bindings[1].key: 0.75}


def unexpected(*args):
    pytest.fail("unexpected scorer call")


def test_mixed_denominator_includes_all_eight_multitoken_choices():
    questions = [choice("single", "red", "blue")]
    questions += [choice(f"multi-{i}", "light blue", "dark green") for i in range(7)]
    large = tuple(f"large choice number {i}" for i in range(len(CODE_ALPHABET) + 1))
    questions.append(choice("large", *large))
    called = []

    def score_native(question, bindings):
        called.append(question.id)
        expected_keys = ("red", "blue") if question.id == "single" else ("A", "B")
        assert tuple(binding.key for binding in bindings) == expected_keys
        return native_score(question, bindings)

    def json_score(question):
        assert question.id == "large"
        called.append(question.id)
        probabilities = dict.fromkeys(large, 0.0)
        probabilities[large[0]], probabilities[large[1]] = 0.1, 0.9
        return json.dumps({"value": large[1], "probabilities": probabilities})

    receipt = evaluate_mixed_choice_batch(
        questions, tokenize_fn=tokenize, native_scorer=score_native, json_fallback=json_score
    )

    assert receipt.total == receipt.native_count + receipt.alias_count + receipt.json_fallback_count
    assert (
        receipt.total,
        receipt.native_count,
        receipt.alias_count,
        receipt.json_fallback_count,
    ) == (9, 1, 7, 1)
    assert (
        [decision.question_id for decision in receipt.decisions]
        == called
        == [question.id for question in questions]
    )
    first, alias, last = receipt.decisions[0], receipt.decisions[1], receipt.decisions[-1]
    assert (first.classification, first.path_used, first.value, first.fallback_reason) == (
        "single_token_native",
        "native_single_token",
        "blue",
        None,
    )
    assert (alias.classification, alias.path_used, alias.value, alias.fallback_reason) == (
        "multi_token_json_fallback",
        "native_code_alias",
        "dark green",
        "multi_token_candidates",
    )
    assert (last.classification, last.path_used, last.value, last.fallback_reason) == (
        "multi_token_json_fallback",
        "json_fallback",
        large[1],
        "alphabet_exhausted",
    )
    assert (first.cost_estimate_tokens, alias.cost_estimate_tokens, last.cost_estimate_tokens) == (
        1,
        1,
        8,
    )
    assert (first.confidence, alias.confidence, last.confidence) == pytest.approx((0.5, 0.5, 0.8))


def test_aliases_skip_colliding_codes_and_use_spaced_tokens():
    question = choice("alias", "light blue", "dark green")

    def tokens(text):
        if text in (" A", " B"):
            return [81]
        if text == " C":
            return [82]
        return [101, 102]

    def score(question, bindings):
        assert [(binding.key, binding.token_ids) for binding in bindings] == [
            ("A", (81,)),
            ("C", (82,)),
        ]
        return {"A": 0.5, "C": 0.5}

    receipt = evaluate_mixed_choice_batch(
        [question], tokenize_fn=tokens, native_scorer=score, json_fallback=unexpected
    )
    assert receipt.decisions[0].value == "light blue"
    assert receipt.decisions[0].confidence == 0


def test_unusable_alphabet_falls_back_to_value_only_json():
    question = choice("json", "light blue", "dark green")
    receipt = evaluate_mixed_choice_batch(
        [question],
        tokenize_fn=lambda _: [101, 102],
        native_scorer=unexpected,
        json_fallback=lambda _: '{"value":"dark green"}',
    )
    assert receipt.json_fallback_count == receipt.total == 1
    assert receipt.decisions[0].confidence is None


@pytest.mark.parametrize("bad_ids", [None, [], [True], [-1], "x", b"x"])
def test_tokenizer_errors_reject_the_batch_before_scoring(bad_ids):
    questions = [choice("ok", "red", "blue"), choice("bad", "light blue", "dark green")]
    with pytest.raises(ValueError, match="question 'bad' routing failed"):
        evaluate_mixed_choice_batch(
            questions,
            tokenize_fn=lambda text: bad_ids if text == "light blue" else tokenize(text),
            native_scorer=unexpected,
            json_fallback=unexpected,
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        {"red": 1.0},
        {"red": 0.3, "blue": 0.3},
        {"red": float("nan"), "blue": 0.5},
        {"red": True, "blue": 0},
    ],
)
def test_invalid_native_probabilities_fail_closed(probabilities):
    with pytest.raises(ValueError, match="native_single_token scoring failed"):
        evaluate_mixed_choice_batch(
            [choice("native", "red", "blue")],
            tokenize_fn=tokenize,
            native_scorer=lambda *_: probabilities,
            json_fallback=unexpected,
        )


@pytest.mark.parametrize(
    "result",
    [
        "oops",
        '{"value":"unknown"}',
        '{"value":"light blue","value":"dark green"}',
        '{"value":"light blue","probabilities":{"light blue":0.2,"dark green":0.8}}',
        '{"value":"light blue","probabilities":{"light blue":0,"dark green":0.5,"lime green":0.5}}',
    ],
)
def test_invalid_json_callback_output_fails_closed(result):
    with pytest.raises(ValueError, match="json_fallback scoring failed"):
        evaluate_mixed_choice_batch(
            [choice("json", "light blue", "dark green", "lime green")],
            tokenize_fn=lambda _: [101, 102],
            native_scorer=unexpected,
            json_fallback=lambda _: result,
        )


def test_native_exception_does_not_trigger_a_second_path():
    def failed(*args):
        raise RuntimeError("offline scorer failed")

    with pytest.raises(ValueError, match="offline scorer failed"):
        evaluate_mixed_choice_batch(
            [choice("native", "red", "blue")],
            tokenize_fn=tokenize,
            native_scorer=failed,
            json_fallback=unexpected,
        )
