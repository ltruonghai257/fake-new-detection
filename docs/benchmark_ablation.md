# A2A ablation benchmark (ViFactCheck)

Script: `scripts/benchmark_ablation.py`. Agents run in-process (same functions the A2A services wrap). No web search is used: evidence comes from a self-built RAG (BM25 over ViFactCheck article contexts, top-5 passages).

## Setup

- Claims: random ViFactCheck **test** statements, labels Supported (REAL) / Refuted (FAKE) only (NEI dropped), restricted to claims whose source article has a locally crawled image (666 candidates), `random.Random(42).shuffle`, first N.
- Image: first existing image of the claim's source article (joined by URL). It is an article illustration, not an image tied to the claim.
- LLM: `gpt-4o-mini`. Evaluator agent: COOLANT. Judge evidence-count weight set to 0 (single evidence pool), except in the `--stance` run.
- 2x2 ablation: debate on/off x evaluator on/off.
  - debate on: advocates debate -> judge (fused score is authoritative) -> expert
  - debate off: expert LLM decides alone from the RAG evidence (+ model signals)
- NEI convention: predictions of NEI are counted as FAKE ("claim not confirmed") in the main table. Strict (NEI = wrong) numbers are given too.

## Main result (300 claims, gold article in the RAG)

| Config | Debate | Evaluator | Acc (NEI=FAKE) | 95% CI | Macro-F1 | Acc (NEI=wrong) | Macro-F1 (NEI=wrong) | NEI | Latency / claim |
|---|:-:|:-:|--:|:-:|--:|--:|--:|--:|--:|
| Baseline (RAG + expert) | no | no | 64.3% | 58.8-69.5 | 0.638 | 64.3% | 0.638 | 0.0% | 8.1 s |
| + Evaluator | no | yes | 54.3% | 48.7-59.9 | 0.480 | 54.3% | 0.480 | 0.0% | 8.7 s |
| + Debate | yes | no | 59.3% | 53.7-64.7 | 0.472 | 59.3% | 0.472 | 0.0% | 56.2 s |
| Full (Debate + Evaluator) | yes | yes | 65.7% | 60.1-70.8 | 0.620 | 59.7% | 0.563 | 10.7% | 57.0 s |

Latency: mean per claim with 6 parallel workers; relative ratios matter more than absolute values (median/P95: baseline 7.9/10.6 s, full 56.4/65.5 s; debate always runs 6 turns).

## Why the F1 is low: each config is biased to one label

Confusion on 300 claims (161 REAL, 139 FAKE); NEI predictions shown separately:

| Config | gold REAL -> pred REAL / FAKE | gold FAKE -> pred REAL / FAKE |
|---|:-:|:-:|
| Baseline | 78 / 83 | 24 / 115 |
| + Evaluator | 29 / 132 | 5 / 134 |
| + Debate | 161 / 0 | 122 / 17 |
| Full | 145 / 2 + 14 NEI | 87 / 34 + 18 NEI |

- Debate leans to REAL, COOLANT leans to FAKE. Together they partly cancel, which is why Full looks better than either alone.
- COOLANT alone is close to noise on this task: AUC REAL-vs-FAKE = 0.569 with the claim as text, 0.511 with the image caption as text (300 claims). It measures image-text consistency, not claim truth.

## Variants (150 claims, first 150 of the same sample)

NEI counted as wrong (strict) accuracy / macro-F1:

| Config | Gold article in RAG | Gold article excluded (`--exclude-gold`) | LLM stance split (`--stance`) |
|---|:-:|:-:|:-:|
| no-debate / no-evaluator | 60.7% / 0.595 | 48.7% / 0.359 | 62.0% / 0.603 |
| no-debate / +evaluator | 53.3% / 0.437 | 48.0% / 0.324 | 54.0% / 0.441 |
| +debate / no-evaluator | 58.0% / 0.467 | 54.0% / 0.467 | 60.0% / 0.504 |
| +debate / +evaluator | 59.3% / 0.574 | 51.3% / 0.524 | 64.0% / 0.601 |

- `--exclude-gold`: accuracy falls to chance level. Without the source article the system finds no relevant evidence; no-debate answers FAKE for 145/150 claims (150/150 with the evaluator). Debate is still REAL-biased (127/150 REAL) even without the gold article, so the REAL bias is not caused by the gold article being in the RAG.
- `--stance`: one LLM call tags each retrieved passage support / refute / irrelevant, so evidence_real (support) and evidence_fake (refute) are both non-empty, as in the production pipeline. Gains are +1 to +5 points, within noise (95% CI about +-8 points at n=150). Debate remains REAL-biased (F1 FAKE 0.29 without evaluator).

## Cost (gpt-4o-mini, $0.15 / $0.60 per 1M input / output tokens)

~$2.4 per 150 claims x 4 configs (about 12M input + 0.9M output tokens, ~5.5k LLM calls).

## Caveats

- Weak LLM, small sample (95% CI about +-5 points at n=300): most gaps between configs are not statistically conclusive.
- Claims are restricted to those with a crawled image; the sample is not the full test set.
- Conclusions apply to this setup (cheap LLM, BM25 RAG, article-level images), not to multi-agent debate in general.

## Reproduce

```
FACTCHECK_LLM_MODEL=gpt-4o-mini .venv/bin/python scripts/benchmark_ablation.py --n 300 --workers 6
# variants: --exclude-gold | --stance | --phobert ; extend a run: --resume logs/benchmark/<run> --n 300
```
