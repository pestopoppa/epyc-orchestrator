from src.graph.helpers import extract_explicit_format_prefix as ex, normalize_format_prefix as nz

P = "Return the answers as a list in the format: solution = [a, b, c]."


def test_extract():
    assert ex(P) == "solution = "
    assert ex("Return in the format: output = {...}") == "output = "
    assert ex("Output format: key = value") is None
    assert ex("What is 2+2? Answer in JSON format.") is None


def test_normalize():
    assert nz("[1, 2, 3]", P) == "solution = [1, 2, 3]"
    assert nz("1, 2, 3", P) == "solution = 1, 2, 3"
    assert nz("solution = [1, 2, 3]", P) == "solution = [1, 2, 3]"
    assert nz("solution=[1, 2, 3]", P) == "solution=[1, 2, 3]"
    assert nz("[ERROR: boom]", P) == "[ERROR: boom]"
    assert nz("[1]", "plain prompt") == "[1]"
