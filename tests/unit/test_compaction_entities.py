from src.classifiers.compaction_entities import (
    build_compaction_repair_prompt,
    check_compaction_output,
    estimate_compaction_length,
    extract_compaction_anchors,
    format_compaction_hint,
    select_best_compaction,
)

SRC = (
    "See arXiv:2503.01840. Files a/b/one.py a/b/two.py a/b/three.py a/b/four.py "
    "ggml/src/ggml-cpu/ops.cpp x/y/six.c. kld_q36=0.000000 PPL=5.7409 cred=0.6 "
    "observe_error = 1.417 mean_kld = 0.000000 diverse = 342.48 exited with code 2"
)


def test_anchors_new_patterns():
    a = extract_compaction_anchors(SRC)
    for lit in ("arXiv:2503.01840", "ggml/src/ggml-cpu/ops.cpp", "kld_q36=0.000000",
                "PPL=5.7409", "cred=0.6", "observe_error = 1.417", "diverse = 342.48",
                "exited with code 2"):
        assert lit in a


def test_estimate():
    assert estimate_compaction_length("abcdefghi", "token") == 3
    assert estimate_compaction_length("a b c", "word") == 3
    assert estimate_compaction_length("a b c", "token") == 3


def test_check_and_repair():
    c = check_compaction_output("see arXiv:2503.01840", SRC, 220, "token")
    assert c.within_budget and "PPL=5.7409" in c.missing_anchors
    assert "arXiv:2503.01840" not in c.missing_anchors
    assert check_compaction_output("x", SRC, 5, "word", completion_reason="length").truncated_tail
    big = check_compaction_output("word " * 300, SRC, 220, "token")
    assert not big.within_budget
    p = build_compaction_repair_prompt("BASE", "draft", big)
    assert "375/220 tokens" in p and "PPL=5.7409" in p and "BASE" in p


def test_select_best():
    good = " ".join(extract_compaction_anchors(SRC))
    assert select_best_compaction("short", good, SRC, 220, "token") == good
    assert select_best_compaction(good, "[ERROR boom]", SRC, 220, "token") == good
    assert select_best_compaction(good, "", SRC, 220, "token") == good
    long = good + " filler" * 400
    assert select_best_compaction(long, good, SRC, 220, "token") == good


def test_hint_bound():
    h = format_compaction_hint(220, "token", SRC)
    assert "arXiv:2503.01840" in h and "3.2" not in h
