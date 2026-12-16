import pytest

from rag.generator import LLMResult
from rag.replay import BudgetExceeded, ReplayClient


class Real:
    def __init__(self):
        self.calls = 0

    def generate(self, model, system, prompt):
        self.calls += 1
        return LLMResult(f"answer to {prompt}", 10, 2)


def test_records_then_replays_without_real_call(tmp_path):
    real = Real()
    c = ReplayClient(real, tmp_path / "rec.jsonl", max_real_calls=1)
    assert c.generate("m", "s", "p1").text == "answer to p1"
    again = ReplayClient(None, tmp_path / "rec.jsonl")  # new process, no real client at all
    assert again.generate("m", "s", "p1").text == "answer to p1"
    assert real.calls == 1 and again.replayed_calls == 1


def test_budget_is_enforced(tmp_path):
    c = ReplayClient(Real(), tmp_path / "rec.jsonl", max_real_calls=1)
    c.generate("m", "s", "p1")
    with pytest.raises(BudgetExceeded):
        c.generate("m", "s", "p2")
    with pytest.raises(BudgetExceeded):
        c.generate("other-model", "s", "p1")  # key includes the model
