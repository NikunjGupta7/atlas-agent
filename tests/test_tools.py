import re

import pytest

from atlas.tools.calculator import calculator
from atlas.tools.datetime_tool import get_datetime


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", "14"), ("(1500 * 0.18) / 12", "22.5"), ("2 ** 10", "1024"), ("-7 // 2", "-4")],
)
def test_calculator_does_exact_arithmetic(expression: str, expected: str) -> None:
    assert calculator.invoke({"expression": expression}) == expected


@pytest.mark.parametrize("expression", ["__import__('os').getcwd()", "x + 1", "9 ** 999999"])
def test_calculator_refuses_anything_but_arithmetic(expression: str) -> None:
    with pytest.raises(ValueError):
        calculator.invoke({"expression": expression})


def test_get_datetime_returns_a_readable_date() -> None:
    result = get_datetime.invoke({"timezone": "Asia/Kolkata"})
    assert re.search(r"\d{4}", result)
