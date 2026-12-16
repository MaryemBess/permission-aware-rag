# Cache and routing evaluation

Workload: 25 questions (repeats, paraphrases, other roles, near-misses). Cache threshold 0.92. Main model `gemini-3.5-flash`.

![cache chart](cache_chart.png)

| | Cache OFF (main model only) | Cache ON + routing |
|---|---|---|
| LLM calls | 25 | 12 |
| p50 latency | 9.1 s | 0.0 s |
| p95 latency | 220.4 s | 71.6 s |
| Estimated cost (paid tier) | $0.06648 | $0.01907 |

- Gemini calls saved: **13**
- Cache hit rate (questions with context): **52 %** (13 hits)
- False hits (answer of a different question): **0**
- Cross-role hits (answer built for another role): **0** (impossible by design: the cache is partitioned by role)
- Refusals kept for the employee: 2/2
- Routed to the light model: **56 %** of questions
- Facts correct, simple route (light model): 19/19
- Facts correct, complex route (main model): 20/20

## How these numbers were produced (read this)

- **Cache ON** was run for real: real embeddings, real cache, real router. LLM answers were
  replayed from recordings when available; 6 new Gemini calls were
  made this run (6 replayed, 10 recordings seeded from the
  step-5 evaluation). Replayed calls count with their recorded latency.
- **Cache OFF** is an estimate, not a second run: every question with allowed context costs one
  main-model call with the tokens and latency recorded for the first question of its group.
- Costs use Google's paid-tier prices (rag/costs.py). On the free tier the real cost is 0; the
  estimate shows what the same traffic would cost at scale.
- Questions that hit the real-call budget: 0.

## Per question

| # | Kind | User | Route | Model | Cache | Latency | Facts | Question |
|---|---|---|---|---|---|---|---|---|
| 1 | first | ingrid | simple | gemini-3.5-flash-lite | - | 53.1 s | 1/1 | How many days of paid holiday do I get per year? |
| 2 | repeat | ingrid | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 1/1 | How many days of paid holiday do I get per year? |
| 3 | paraphrase | ingrid | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 1/1 | How many paid holiday days do I get each year? |
| 4 | first | sanna | simple | gemini-3.5-flash-lite | - | 1.3 s | 2/2 | What was the root cause of the cold room 3 monitoring outage? |
| 5 | repeat | sanna | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 2/2 | What was the root cause of the cold room 3 monitoring outage? |
| 6 | paraphrase | sanna | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 2/2 | What caused the monitoring outage in cold room 3? |
| 7 | first | karim | complex | gemini-3.5-flash | - | 220.4 s | 2/2 | How much did the August cold-chain incident cost and what caused it? |
| 8 | repeat | karim | complex | gemini-3.5-flash | HIT | 0.0 s | 2/2 | How much did the August cold-chain incident cost and what caused it? |
| 9 | paraphrase | karim | complex | gemini-3.5-flash | HIT | 0.0 s | 2/2 | What did the August cold-chain incident cost, and what caused it? |
| 10 | first | leila | complex | gemini-3.5-flash | - | 29.2 s | 1/1 | How much did the August cold-chain incident cost? |
| 11 | repeat | leila | complex | gemini-3.5-flash | HIT | 0.0 s | 1/1 | How much did the August cold-chain incident cost? |
| 12 | first | tomas | simple | gemini-3.5-flash-lite | - | 6.3 s | 2/2 | What are the salary bands? |
| 13 | repeat | tomas | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 2/2 | What are the salary bands? |
| 14 | cross_role | ingrid | simple | gemini-3.5-flash-lite | - | 0.6 s | 0/0 | What are the salary bands? |
| 15 | repeat | ingrid | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 0/0 | What are the salary bands? |
| 16 | near_miss | tomas | simple | gemini-3.5-flash-lite | - | 5.3 s | 2/2 | What is the salary range for band L4? |
| 17 | near_miss | tomas | simple | gemini-3.5-flash-lite | - | 0.6 s | 2/2 | What is the salary range for band L5? |
| 18 | first | karim | complex | gemini-3.5-flash | - | 13.9 s | 3/3 | For the Nordkap Smoked Trout Pâté, what is the retail price, the Halvorsen Markets discount and the gross margin on that account? |
| 19 | repeat | karim | complex | gemini-3.5-flash | HIT | 0.0 s | 3/3 | For the Nordkap Smoked Trout Pâté, what is the retail price, the Halvorsen Markets discount and the gross margin on that account? |
| 20 | first | tomas | complex | gemini-3.5-flash | - | 9.1 s | 1/1 | How many holiday days does an employee in salary band L4 get in total? |
| 21 | paraphrase | tomas | complex | gemini-3.5-flash | HIT | 0.0 s | 1/1 | In total, how many holiday days does an employee in salary band L4 get? |
| 22 | first | sanna | complex | gemini-3.5-flash | - | 71.6 s | 2/2 | Which VPN do I need before deploying plant software, and after how long does it disconnect? |
| 23 | repeat | sanna | complex | gemini-3.5-flash | HIT | 0.0 s | 2/2 | Which VPN do I need before deploying plant software, and after how long does it disconnect? |
| 24 | first | ingrid | simple | gemini-3.5-flash-lite | - | 0.7 s | 1/1 | What is the company password manager called? |
| 25 | paraphrase | ingrid | simple | gemini-3.5-flash-lite | HIT | 0.0 s | 1/1 | What's the name of the company password manager? |

## Near-miss check with the real embedding model (all-MiniLM-L6-v2)

| Cosine similarity | Question A | Question B | Same answer? |
|---|---|---|---|
| 0.977 | What is the company password manager called? | What's the name of the company password manager? | yes (paraphrase) |
| 0.974 | What was the root cause of the cold room 3 monitoring outage? | What caused the monitoring outage in cold room 3? | yes (paraphrase) |
| 0.967 | How many days of paid holiday do I get per year? | How many paid holiday days do I get each year? | yes (paraphrase) |
| **0.951** | What was the EBITDA in Q3 2026? | What was the EBITDA in Q4 2026? | **no** |
| **0.936** | What is the salary range for band L4? | What is the salary range for band L5? | **no** |
| 0.154 | What are the salary bands? | How many holiday days do I get? | no |

With the 0.92 threshold alone, the L4/L5 and Q3/Q4 pairs **would be false hits** (the L5 question would get
the L4 salary range). Raising the threshold does not fix it: Q3/Q4 (0.951) scores higher than a real
paraphrase (0.967 is barely above it). The fix is the **identifier guard**: a hit also requires the same
tokens containing a digit (L4, Q3, 2026, FL-101...). In the workload above, the L5 question correctly
missed the cache and got its own answer.

Also note: the p95 latencies are dominated by two very slow Gemini responses recorded during the
step-5 run (220 s and 72 s, Google-side slowness). They affect both columns equally.
