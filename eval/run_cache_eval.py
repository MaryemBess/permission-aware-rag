"""Cache + routing evaluation: cache ON (with routing) vs a cache-OFF baseline.

How it stays cheap on the free quota:
- LLM calls go through rag.replay.ReplayClient: answers recorded earlier
  (eval/cache/llm_calls.jsonl, seeded from the step-5 answer cache) are
  replayed; at most --max-real-calls new Gemini calls are made.
- The cache-ON run is executed for real (real embeddings, real cache, real router).
- The cache-OFF / no-routing baseline is a REPLAY ESTIMATE: every question with
  allowed context costs one call on the main model, using the tokens and
  latency recorded for the first question of its group.

Usage:  python eval/run_cache_eval.py [--max-real-calls 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.cache import SemanticCache, index_version  # noqa: E402
from rag.costs import estimate_cost  # noqa: E402
from rag.evaluation import fact_hits, is_refusal  # noqa: E402
from rag.generator import NO_ANSWER, Generator, build_prompt  # noqa: E402
from rag.pipeline import Pipeline  # noqa: E402
from rag.replay import ReplayClient  # noqa: E402
from rag.retriever import Retriever  # noqa: E402

EVAL_DIR = ROOT / "eval"
RECORDS = EVAL_DIR / "cache" / "llm_calls.jsonl"


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return float(s[idx])


def seed_from_answer_cache(replay: ReplayClient, chunks_by_id: dict) -> int:
    """Turn step-5 cached answers into replay records (same prompt => same call)."""
    path = EVAL_DIR / "cache" / "answers.jsonl"
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if not rec.get("model_used") or not rec.get("retrieved"):
            continue
        chunks = [chunks_by_id[c] for c in rec["retrieved"] if c in chunks_by_id]
        prompt = build_prompt(rec["question"], chunks)
        before = len(replay.records)
        replay.add_record(rec["model_used"], prompt, rec["answer"], rec["input_tokens"],
                          rec["output_tokens"], rec["latency_ms"], "seeded:eval/cache/answers.jsonl")
        n += len(replay.records) - before
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-real-calls", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    items = yaml.safe_load((EVAL_DIR / "cache_workload.yaml").read_text(encoding="utf-8"))["items"]
    retriever = Retriever.from_files(
        ROOT / "data" / "index", ROOT / "data" / "users.yaml", ROOT / "logs" / "cache_eval_audit.jsonl"
    )
    env_gen = Generator.from_env(ROOT / ".env")  # reads model names + key from .env
    replay = ReplayClient(env_gen.client, RECORDS, max_real_calls=args.max_real_calls)
    seed_from_answer_cache(replay, {c.chunk_id: c for c in retriever.index.chunks})
    seeded = sum(1 for rec in replay.records.values() if rec["source"].startswith("seeded"))
    generator = Generator(replay, env_gen.model, env_gen.fallback_model)

    cache_file = EVAL_DIR / "cache" / "cache_eval.sqlite"
    cache_file.unlink(missing_ok=True)  # start the experiment with an empty cache
    kwargs = {} if args.threshold is None else {"threshold": args.threshold}
    cache = SemanticCache(cache_file, index_version=index_version(retriever.index.manifest), **kwargs)
    pipeline = Pipeline(retriever, generator, cache=cache, routing=True)

    # (role, question) -> group, for every answer that was generated and stored in the cache.
    stored_by: dict[tuple[str, str], str] = {}
    group_cost: dict[str, tuple[int, int, int]] = {}  # group -> (in, out, latency) of its first call
    rows = []
    for item in items:
        replay.simulated_ms = 0
        real_before = replay.real_calls
        t0 = time.perf_counter()
        r = pipeline.ask(item["user"], item["question"])
        wall = (time.perf_counter() - t0) * 1000
        latency = wall + replay.simulated_ms  # replayed calls take ~0 ms; add recorded latency

        false_hit = cross_role = False
        if r.cache_hit:
            # Which stored answer was reused, and who was it generated for?
            # Stored entries are keyed by (role, question). If the reused question was only ever
            # stored for ANOTHER role, the lookup below fails and we flag a cross-role hit.
            src_group = stored_by.get((r.role, r.cache_source))
            cross_role = src_group is None
            false_hit = src_group != item["group"]
        elif r.llm_calls:
            stored_by.setdefault((r.role, item["question"]), item["group"])
            if item["group"] not in group_cost:
                group_cost[item["group"]] = (r.input_tokens or 0, r.output_tokens or 0, int(latency))
        found, total = fact_hits(r.answer, item.get("facts", []))
        refused = is_refusal(r.status, r.answer, NO_ANSWER)
        rows.append({
            "group": item["group"], "kind": item["kind"], "user": item["user"], "role": r.role,
            "question": item["question"], "status": r.status, "cache_hit": r.cache_hit,
            "route": r.route, "model": r.model, "llm_calls": r.llm_calls,
            "real_calls": replay.real_calls - real_before, "latency_ms": round(latency),
            "tokens_in": r.input_tokens, "tokens_out": r.output_tokens,
            "estimated_cost": r.estimated_cost, "facts_found": found, "facts_total": total,
            "refused": refused, "expect_refusal": bool(item.get("expect_refusal")),
            "false_hit": false_hit, "cross_role_hit": cross_role,
            "citations": r.citations, "answer": r.answer,
        })

    write_outputs(rows, replay, seeded, pipeline, group_cost, cache)


def write_outputs(rows, replay, seeded, pipeline, group_cost, cache) -> None:
    main_model = pipeline.generator.model
    with_ctx = [r for r in rows if r["route"] is not None]

    # ---- cache ON (measured) ----
    on_calls = sum(r["llm_calls"] for r in rows)
    on_lat = [r["latency_ms"] for r in rows]
    on_cost = sum(r["estimated_cost"] for r in rows)
    hits = [r for r in rows if r["cache_hit"]]
    # ---- cache OFF baseline (replay estimate, main model, no routing) ----
    off_calls = len(with_ctx)
    off_lat, off_cost = [], 0.0
    for r in rows:
        tin, tout, lat = group_cost.get(r["group"], (r["tokens_in"] or 0, r["tokens_out"] or 0, r["latency_ms"]))
        if r["route"] is None:
            off_lat.append(r["latency_ms"])
            continue
        off_lat.append(lat)
        off_cost += estimate_cost(main_model, tin, tout)

    answered = [r for r in rows if r["facts_total"]]
    by_route = {}
    for name in ("simple", "complex"):
        sub = [r for r in answered if r["route"] == name]
        by_route[name] = {
            "questions": sum(1 for r in with_ctx if r["route"] == name),
            "facts_found": sum(r["facts_found"] for r in sub),
            "facts_total": sum(r["facts_total"] for r in sub),
        }
    summary = {
        "questions": len(rows),
        "threshold": cache.threshold,
        "cache_hits": len(hits),
        "hit_rate": len(hits) / len(with_ctx) if with_ctx else 0.0,
        "false_hits": sum(r["false_hit"] for r in rows),
        "cross_role_hits": sum(r["cross_role_hit"] for r in rows),
        "refusals_correct": sum(r["refused"] for r in rows if r["expect_refusal"]),
        "refusals_expected": sum(r["expect_refusal"] for r in rows),
        "routed_to_light": sum(1 for r in with_ctx if r["route"] == "simple") / len(with_ctx),
        "quality_by_route": by_route,
        "on": {"llm_calls": on_calls, "p50_ms": pct(on_lat, 50), "p95_ms": pct(on_lat, 95), "cost_usd": on_cost},
        "off": {"llm_calls": off_calls, "p50_ms": pct(off_lat, 50), "p95_ms": pct(off_lat, 95),
                "cost_usd": off_cost},
        "calls_saved": off_calls - on_calls,
        "real_gemini_calls_this_run": replay.real_calls,
        "replayed_calls": replay.replayed_calls,
        "seeded_records": seeded,
        "budget_errors": sum(r["status"] == "error" for r in rows),
    }
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "cache.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    chart = EVAL_DIR / "cache_chart.png"
    make_chart(summary, chart)
    (EVAL_DIR / "cache_report.md").write_text(report_md(summary, rows, main_model), encoding="utf-8")

    for r in rows:
        tag = "HIT " if r["cache_hit"] else ("call" if r["llm_calls"] else "----")
        print(f"{tag} {r['kind']:<10} {r['user']:<7} {r['route'] or '-':<8} {r['model'] or '-':<22} "
              f"{r['latency_ms']:>6} ms  facts {r['facts_found']}/{r['facts_total']}  {r['question'][:55]}")
    print()
    print(json.dumps(summary, indent=2))


def make_chart(s: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("LLM calls", s["off"]["llm_calls"], s["on"]["llm_calls"], "{:.0f}"),
        ("p95 latency (s)", s["off"]["p95_ms"] / 1000, s["on"]["p95_ms"] / 1000, "{:.1f}"),
        ("Est. cost (USD, paid tier)", s["off"]["cost_usd"], s["on"]["cost_usd"], "{:.4f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (title, off, on, fmt) in zip(axes, metrics, strict=True):
        bars = ax.bar(["cache OFF\n(main model)", "cache ON\n+ routing"], [off, on], color=["#9aa5b1", "#2b7a78"])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        for b, v in zip(bars, [off, on], strict=True):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=10)
    fig.suptitle(f"Semantic cache + routing on a {s['questions']}-question workload", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_md(s: dict, rows: list[dict], main_model: str) -> str:
    def usd(x):
        return f"${x:.5f}"

    q = s["quality_by_route"]
    lines = [
        "# Cache and routing evaluation",
        "",
        f"Workload: {s['questions']} questions (repeats, paraphrases, other roles, near-misses). "
        f"Cache threshold {s['threshold']}. Main model `{main_model}`.",
        "",
        "![cache chart](cache_chart.png)",
        "",
        "| | Cache OFF (main model only) | Cache ON + routing |",
        "|---|---|---|",
        f"| LLM calls | {s['off']['llm_calls']} | {s['on']['llm_calls']} |",
        f"| p50 latency | {s['off']['p50_ms'] / 1000:.1f} s | {s['on']['p50_ms'] / 1000:.1f} s |",
        f"| p95 latency | {s['off']['p95_ms'] / 1000:.1f} s | {s['on']['p95_ms'] / 1000:.1f} s |",
        f"| Estimated cost (paid tier) | {usd(s['off']['cost_usd'])} | {usd(s['on']['cost_usd'])} |",
        "",
        f"- Gemini calls saved: **{s['calls_saved']}**",
        f"- Cache hit rate (questions with context): **{s['hit_rate'] * 100:.0f} %** ({s['cache_hits']} hits)",
        f"- False hits (answer of a different question): **{s['false_hits']}**",
        f"- Cross-role hits (answer built for another role): **{s['cross_role_hits']}** (impossible by design: "
        "the cache is partitioned by role)",
        f"- Refusals kept for the employee: {s['refusals_correct']}/{s['refusals_expected']}",
        f"- Routed to the light model: **{s['routed_to_light'] * 100:.0f} %** of questions",
        f"- Facts correct, simple route (light model): {q['simple']['facts_found']}/{q['simple']['facts_total']}",
        f"- Facts correct, complex route (main model): {q['complex']['facts_found']}/{q['complex']['facts_total']}",
        "",
        "## How these numbers were produced (read this)",
        "",
        "- **Cache ON** was run for real: real embeddings, real cache, real router. LLM answers were",
        f"  replayed from recordings when available; {s['real_gemini_calls_this_run']} new Gemini calls were",
        f"  made this run ({s['replayed_calls']} replayed, {s['seeded_records']} recordings seeded from the",
        "  step-5 evaluation). Replayed calls count with their recorded latency.",
        "- **Cache OFF** is an estimate, not a second run: every question with allowed context costs one",
        "  main-model call with the tokens and latency recorded for the first question of its group.",
        "- Costs use Google's paid-tier prices (rag/costs.py). On the free tier the real cost is 0; the",
        "  estimate shows what the same traffic would cost at scale.",
        f"- Questions that hit the real-call budget: {s['budget_errors']}.",
        "",
        "## Per question",
        "",
        "| # | Kind | User | Route | Model | Cache | Latency | Facts | Question |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['kind']} | {r['user']} | {r['route'] or '-'} | {r['model'] or '-'} | "
            f"{'HIT' if r['cache_hit'] else '-'} | {r['latency_ms'] / 1000:.1f} s | "
            f"{r['facts_found']}/{r['facts_total']} | {r['question']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
