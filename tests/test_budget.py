import pytest
from src.pipeline.budget import Budget

def test_budget_enforcement():
    b = Budget(max_input=10, max_output=10, max_total=15)
    b.account(5, 5)
    assert b.usage["total"] == 10
    with pytest.raises(RuntimeError):
        b.account(20, 0)
