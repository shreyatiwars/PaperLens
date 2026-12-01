# PaperLens evaluation report — baseline (before evaluation-driven fixes)

Generated 2026-12-01 14:29 · 27 questions ({'answerable': 19, 'unanswerable': 4, 'off_topic': 4}) · embedding `sentence-transformers/all-MiniLM-L6-v2` · LLM `llama3.1:8b`

## Retrieval (answerable questions, gold = chunk containing a verbatim quote)

| mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| dense | 37% | 47% | 53% | 0.46 |
| bm25 | 47% | 79% | 84% | 0.65 |
| hybrid | 42% | 68% | 74% | 0.58 |
| hybrid + rerank | 74% | 84% | 89% | 0.79 |

Relevance gate (threshold 0.4, no LLM): refuses 100% of off-topic, 25% of unanswerable and 0% of answerable questions.

## Chunk size (hybrid retrieval)

| chunk size | overlap | chunks | avg chars | >256 tokens | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|---|---|---|
| 400 | 75 | 1587 | 321 | 0 | 26% | 63% | 68% | 0.47 |
| 800 | 150 | 788 | 682 | 0 | 42% | 68% | 74% | 0.58 |
| 1200 | 225 | 540 | 1025 | 193 | 42% | 58% | 84% | 0.56 |

## Generation: rag

| metric | value |
|---|---|
| unanswerable questions refused | 100% |
| off-topic questions refused | 100% |
| answerable questions wrongly refused | 16% |
| answer contains expected facts | 88% (of 16 answered) |
| a citation points to a gold chunk | 75% |
| faithfulness (LLM judge, sentence level) | 77% (16 judged) |
| mean seconds per question | 12 |

## Generation: agent

| metric | value |
|---|---|
| unanswerable questions refused | 100% |
| off-topic questions refused | 100% |
| answerable questions wrongly refused | 37% |
| answer contains expected facts | 83% (of 12 answered) |
| a citation points to a gold chunk | 67% |
| faithfulness (LLM judge, sentence level) | 82% (12 judged) |
| mean seconds per question | 33 |

## Caveats

- Small question set (hand-written from 3 papers); differences of one question move a metric by 5 percentage points or more.
- Gold labels are verbatim phrases, so hit@k measures finding *the* passage that states the fact; another passage that paraphrases it counts as a miss.
- The faithfulness judge is the same local model that generated the answers.
