"""Record / replay LLM client for evaluations on a small free quota.

Every real call is saved (text, tokens, latency) keyed by (model, prompt).
Later runs replay the recording instead of calling the API, and report the
recorded latency as ``simulated_ms`` so latency statistics stay realistic.
A hard cap on real calls protects the daily quota.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from rag.generator import LLMClient, LLMResult, RetryableLLMError


class BudgetExceeded(RetryableLLMError):
    """The evaluation's real-call budget is used up."""


def call_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


class ReplayClient:
    def __init__(self, real: LLMClient | None, path: str | Path, max_real_calls: int = 0):
        self.real = real
        self.path = Path(path)
        self.max_real_calls = max_real_calls
        self.real_calls = 0
        self.replayed_calls = 0
        self.simulated_ms = 0  # recorded latency of replayed calls since last reset
        self.records: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec

    def add_record(self, model: str, prompt: str, text: str, input_tokens, output_tokens,
                   latency_ms: int, source: str) -> None:
        key = call_key(model, prompt)
        if key in self.records:
            return
        rec = {"key": key, "model": model, "text": text, "input_tokens": input_tokens,
               "output_tokens": output_tokens, "latency_ms": latency_ms, "source": source}
        self.records[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def generate(self, model: str, system: str, prompt: str) -> LLMResult:
        rec = self.records.get(call_key(model, prompt))
        if rec is not None:
            self.replayed_calls += 1
            self.simulated_ms += rec["latency_ms"] or 0
            return LLMResult(rec["text"], rec["input_tokens"], rec["output_tokens"])
        if self.real is None or self.real_calls >= self.max_real_calls:
            raise BudgetExceeded(f"{model}: real-call budget ({self.max_real_calls}) used up")
        self.real_calls += 1
        start = time.perf_counter()
        out = self.real.generate(model, system, prompt)
        ms = int((time.perf_counter() - start) * 1000)
        self.add_record(model, prompt, out.text, out.input_tokens, out.output_tokens, ms, "live")
        return out
