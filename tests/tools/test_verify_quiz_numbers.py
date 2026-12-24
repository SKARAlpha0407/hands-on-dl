"""tools/verify_quiz_numbers.py"""

import json

import numpy as np
import pytest
import verify_quiz_numbers as tool


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("1 / (1 + math.exp(-2))", 0.8807970779778823),
        ("np.mean((np.array([1, 2]) - np.array([1, 4])) ** 2)", 2),
        ("sum(w * x for w, x in zip([1, 2], [3, 4]) if w > 1)", 8),
        ("(np.ones((2, 3)) @ np.ones(3)).shape == (2,)", True),
        ("np.linalg.svd(np.eye(2)).S.sum()", 2),
        ("np.arange(6).reshape(2, 3)[1, ::-1][0]", 5),
        ("28 * 28 * 128 + 128", 100480),
        ("round(2 / 3, 2) if 2 > 1 else 0", 0.67),
        ("[a * b for a in [1, 2] for b in [3, 4]][-1]", 8),
        ("1 < 2 < 3 and not 3 < 2 < 1", True),
        ("[1, 2, 2].count(2)", 2),
        ("pow(2, 10) + 2**3 + (-7) // 2", 1028),
        ("max(*[1, 5], key=abs)", 5),
    ],
)
def test_expressions(expression, value):
    assert tool.evaluate(expression) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "open('/etc/passwd')",
        "eval('1')",
        "getattr(np, 'load')",
        "().__class__.__base__",
        "'{0.__class__}'.format(np)",
        "f'{np}'",
        "'a' * 10",
        "lambda: 1",
        "(x := 1)",
        "np.load('x.npy')",
        "np.savetxt('x', [1])",
        "np.ones(3).tofile('x')",
        "np.ones(3).ctypes",
        "np.lib.format",
        "np.testing.assert_equal(1, 1)",
        "np.random.bit_generator",
        "np.linalg.inv.__globals__",
        "math.__loader__",
        "9 ** 9 ** 9",
        "sum(**{'x': 1})",
        "1 << 2",
    ],
)
def test_everything_else_is_refused(expression):
    with pytest.raises(tool.NotAllowed):
        tool.evaluate(expression)


def test_an_endless_expression_is_stopped(monkeypatch):
    monkeypatch.setattr(tool, "SECONDS", 1)
    with pytest.raises(TimeoutError):
        tool.evaluate("sum(1 for a in range(10**9))")


def test_loop_names_do_not_leak():
    with pytest.raises(tool.NotAllowed):
        tool.evaluate("[sum(x for x in [1]), x]")


def numeric(answer, verify, tolerance=0.01):
    return {
        "id": "q",
        "type": "numeric",
        "answer": answer,
        "tolerance": tolerance,
        "verify": verify,
    }


def choice(verify):
    return {"id": "q", "type": "single", "verify": verify}


@pytest.mark.parametrize(
    ("question", "problem"),
    [
        (numeric(0.33, "1 / 3"), None),
        (numeric(0.3, "0.1 + 0.21"), None),  # exactly on the edge of the tolerance
        (numeric(0.35, "1 / 3"), "verify gives 0.3333333333"),
        (numeric(1, "np.array([1.0]) * 1"), None),
        (numeric(1, "np.ones(2)"), "not one number"),
        (numeric(1, "2 > 1"), "not one number"),
        (numeric(1, "np.log(np.array(0.0))"), "divide by zero"),
        (numeric(1, "np.inf * 1"), "it gives inf"),
        (numeric(1, "1 +"), "invalid syntax"),
        (numeric(1, ""), "must be an expression"),
        ({"id": "q", "type": "numeric", "answer": 1}, 'has no "verify"'),
        ({"id": "q", "type": "numeric", "verify": "1 * 1"}, "has no 'answer'"),
        (choice("2 + 2 == 4"), None),
        (choice("np.all(np.eye(2) >= 0)"), None),
        (choice("2 + 2 == 5"), "verify is false"),
        (choice("2 + 2"), "must be True or False"),
        ({"id": "q", "type": "multi"}, None),
    ],
)
def test_questions(question, problem):
    found, _note = tool.check_question(question)
    if problem is None:
        assert found is None
    else:
        assert problem in found


def test_suspicious_questions_get_a_note():
    assert "only repeats" in tool.check_question(numeric(-3, "-3"))[1]
    assert "only repeats" in tool.check_question(choice("True"))[1]
    assert "accepts 0" in tool.check_question(numeric(0.01, "1 / 100", 0.05))[1]
    assert tool.check_question(numeric(0, "1 - 1"))[1] is None


def test_command_line(tmp_path, capsys):
    folder = tmp_path / "src" / "content" / "quizzes"
    folder.mkdir(parents=True)
    assert tool.main([], root=tmp_path) == 1

    def write(name, questions):
        quiz = {"lesson": name, "checks": [choice("1 < 2")], "questions": questions}
        (folder / f"{name}.json").write_text(json.dumps(quiz))

    write("01-good", [numeric(0.5, "1 / 2"), {"id": "o", "type": "order"}])
    write("02-literal", [numeric(3, "3")])
    capsys.readouterr()
    assert tool.main([], root=tmp_path) == 0
    assert "4 expressions in 2 quizzes: 0 wrong, 1 notes" in capsys.readouterr().out
    assert tool.main(["--strict"], root=tmp_path) == 1
    assert tool.main(["--strict", "01"], root=tmp_path) == 0
    with pytest.raises(SystemExit):
        tool.main(["09"], root=tmp_path)
    write("03-wrong", [numeric(0.5, "1 / 3")])
    (folder / "04-broken.json").write_text("{")
    capsys.readouterr()
    assert tool.main([], root=tmp_path) == 1
    shown = capsys.readouterr().out
    assert "wrong   03-wrong q: the answer is 0.5 (within 0.01)" in shown
    assert "04-broken.json: it is not a quiz" in shown


def test_numpy_values_count_as_numbers_and_truth():
    assert tool.as_number(np.float32(0.5)) == 0.5
    assert tool.as_truth(np.bool_(True)) is True
