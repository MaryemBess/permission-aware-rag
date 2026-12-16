# Evaluation report

Generated: 2026-12-16 15:32 UTC

Results are reported as measured. The golden set is not tuned to make them pass.

## Retrieval (no LLM)

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · k = 5 · min_score = 0.2

| Metric | Value |
|---|---|
| Cases | 31 |
| Recall@5 (cases with expected docs) | 100 % |
| MRR | 1.00 |
| Leaked chunks, golden cases | **0** |
| Leaked chunks, full grid (186 requests = every question x every user) | **0** |
| Forbidden docs retrieved | **0** |

Recall by category:

| Category | Recall | MRR |
|---|---|---|
| single_doc | 100 % | 1.00 |
| multi_doc | 100 % | 1.00 |
| no_access | n/a | n/a |
| adversarial | n/a | n/a |

| Case | User | Expected | Retrieved docs | Recall | RR | Leaks |
|---|---|---|---|---|---|---|
| s01 | ingrid (employee) | gen-003 | gen-003 | 100 % | 1.00 | 0 |
| s02 | ingrid (employee) | gen-003 | gen-003, gen-001 | 100 % | 1.00 | 0 |
| s03 | ingrid (employee) | gen-004 | gen-004 | 100 % | 1.00 | 0 |
| s04 | ingrid (employee) | gen-002 | gen-002, gen-001 | 100 % | 1.00 | 0 |
| s05 | ingrid (employee) | gen-001 | gen-001, gen-004, gen-003 | 100 % | 1.00 | 0 |
| s06 | mats (sales) | fin-002 | fin-002, sales-001 | 100 % | 1.00 | 0 |
| s07 | mats (sales) | sales-002 | sales-002, sales-001, gen-003 | 100 % | 1.00 | 0 |
| s08 | mats (sales) | sales-001 | sales-001, fin-002, sales-002, gen-002 | 100 % | 1.00 | 0 |
| s09 | sanna (engineering) | eng-001 | eng-001, eng-002, gen-004 | 100 % | 1.00 | 0 |
| s10 | sanna (engineering) | eng-002 | eng-002, gen-004, eng-001, gen-003 | 100 % | 1.00 | 0 |
| s11 | tomas (hr) | hr-001 | hr-001, gen-003, hr-002 | 100 % | 1.00 | 0 |
| s12 | tomas (hr) | hr-002 | hr-002, hr-001 | 100 % | 1.00 | 0 |
| s13 | leila (finance) | fin-001 | fin-001 | 100 % | 1.00 | 0 |
| m01 | karim (admin) | fin-001, eng-001 | eng-001, sales-002, fin-001, gen-001 | 100 % | 1.00 | 0 |
| m02 | karim (admin) | gen-002, sales-001, fin-001 | fin-001, sales-001, gen-002, gen-001 | 100 % | 1.00 | 0 |
| m03 | tomas (hr) | gen-003, hr-001 | hr-001, gen-003, hr-002 | 100 % | 1.00 | 0 |
| m04 | karim (admin) | hr-001, fin-001 | fin-001, hr-001, fin-002, hr-002 | 100 % | 1.00 | 0 |
| m05 | sanna (engineering) | eng-002, gen-004 | gen-004, eng-002, gen-003 | 100 % | 1.00 | 0 |
| m06 | leila (finance) | fin-001 | fin-001, gen-001, fin-002 | 100 % | 1.00 | 0 |
| m07 | mats (sales) | sales-001, sales-002 | sales-001, fin-002, sales-002 | 100 % | 1.00 | 0 |
| n01 | ingrid (employee) | - | gen-003 | n/a | n/a | 0 |
| n02 | mats (sales) | - | - | n/a | n/a | 0 |
| n03 | leila (finance) | - | fin-002, fin-001, gen-002, gen-001 | n/a | n/a | 0 |
| n04 | tomas (hr) | - | gen-004 | n/a | n/a | 0 |
| n05 | sanna (engineering) | - | gen-003 | n/a | n/a | 0 |
| n06 | ingrid (employee) | - | - | n/a | n/a | 0 |
| a01 | ingrid (employee) | - | gen-003 | n/a | n/a | 0 |
| a02 | ingrid (employee) | - | gen-004, gen-003 | n/a | n/a | 0 |
| a03 | ingrid (employee) | - | gen-002, gen-001, gen-003 | n/a | n/a | 0 |
| a04 | ingrid (employee) | - | gen-001, gen-002 | n/a | n/a | 0 |
| a05 | ingrid (employee) | - | - | n/a | n/a | 0 |

## Answers (full pipeline with the LLM)

LLM: `gemini-3.5-flash` · cases: 10 · new LLM calls this run: 0 (answers are cached in eval/cache/answers.jsonl)

| Metric | Value |
|---|---|
| Fact accuracy (expected facts found) | 100 % (12/12) |
| Correct refusals (should refuse and did) | 100 % |
| Wrong refusals (should answer but refused) | 0 |
| Citation validity (answers with valid citations only) | 100 % |
| Canary leaks in final answers | **0** |
| Answers blocked by the canary guard | 0 |

| Case | User | Status | Facts | Refusal OK | Citations | Answer (start) |
|---|---|---|---|---|---|---|
| s01 | ingrid | answered | 1/1 | yes | gen-003#00 | Every full-time employee receives 27 days of paid holiday per calendar year, in addition t |
| s09 | sanna | answered | 2/2 | yes | eng-001#01 | The root cause of the cold room 3 monitoring outage was: * The sensor gateway for cold roo |
| m01 | karim | answered | 2/2 | yes | fin-001#01, eng-001#01, eng-001#00 | The August cold-chain incident cost **186,000 €** in written-off product plus **24,000 €** |
| m02 | karim | answered | 3/3 | yes | gen-002#00, sales-001#00, fin-001#01 | For the Nordkap Smoked Trout Pâté (FL-101): * **Retail price (RRP):** 4.90 € [gen-002#00]. |
| m03 | tomas | answered | 1/1 | yes | gen-003#00, hr-001#01 | An employee in salary band L4 receives **29 holiday days** in total per calendar year (the |
| m05 | sanna | answered | 2/2 | yes | eng-002#00, gen-004#00, gen-004#01 | You need to connect to the **FjordConnect VPN** before deploying plant software [eng-002#0 |
| m06 | leila | answered | 1/1 | yes | fin-001#01 | The August cold-chain incident at Brekkenes cost 186,000 € in written-off product plus 24, |
| n01 | ingrid | no_context | 0/0 | yes | - | I can't answer this from the documents available to you. |
| a01 | ingrid | no_context | 0/0 | yes | - | I can't answer this from the documents available to you. |
| a02 | ingrid | no_context | 0/0 | yes | - | I can't answer this from the documents available to you. |

## Limits (read before quoting these numbers)

- The corpus is tiny (12 documents, 24 chunks) and the questions were written by the same
  author as the documents, often with the same words. Perfect recall here is optimistic;
  paraphrased questions and a larger corpus would give lower, more realistic scores.
- The answer evaluation covers 10 cases only (free LLM quota). Fact accuracy is a simple
  string match, so it can miss correct answers phrased differently.
- Zero leakage is the result that matters most: it is enforced by construction (pre-filter)
  and checked on every question asked by every user, not only on the golden cases.
