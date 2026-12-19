# Hidden-state residual injection: results (Qwen4-35B-A3B, UD-Q4_K_XL, llama.cpp)

All runs: greedy decoding, 12 new tokens, student = short window (last 26 lines of the document, ~550 tokens).
Question: "Which country is the employer of Alice headquartered in?"
Facts (placed at the start of an 8,569-token document): Alice works for Company X. Company X is headquartered in Paris.
Paris is the capital of France.

## A. Context-only reference
| Condition | Answer |
|---|---|
| Long context (8.5K, teacher, no gold) | France |
| Short context only (student) | cannot determine |
| Short context + RAG (the three facts placed in the prompt) | France |
| Short context + RAG, second question ("capital of the country ...") | France |

## B. Oracle technical check: residual from the long-context run on this question (NOT compression)
The residual at each answer step is h_teacher - h_student (teacher run on the same question; the teacher's own greedy
answer is used for teacher forcing, no gold), injected into the same layer at the same answer step.
| layer (fraction) | alpha 0.5 | alpha 1.0 | alpha 2.0 | alpha 4.0 |
|---|---|---|---|---|
| 10 (25%) | cannot determine | "I'm unable to answer" | no answer | no answer |
| 20 (50%) | cannot determine | no answer | no answer | no answer |
| 30 (75%) | "United States" | "United States" | Australia | garbage |
| 39 (final) | France | France | France France | France France |

Residual norm of the answer rows: layer 10 0.95, layer 20 7.5, layer 30 42.7, layer 39 112.3.

## C. Question-independent memory (built from the document alone, window 512)
Residual at a document position p and layer L: h_teacher(full document up to p) - h_student(512-token window).
Injected at answer step 0 (Oracle choice of the position), alpha 0.5 / 1 / 2, layers 10 / 20 / 30 / 39:
**no run produced France** (all answered "cannot determine" or similar).
- Fact positions 2, 10, 17 (inside the first 512 tokens): residual is exactly zero, because the window already contains the
  whole history. The memory has nothing to carry there.
- Document end (position 8568) at layer 39, alpha 1 and 2: answers "Alice" (wrong entity), not France.
- Middle (position 4000): no correct answer.
- Control: Company X position (2) at layer 39: no answer.
- Composition of positions 10 and 17 (and 2, 10, 17 together) at layer 39: no France.

## D. Standard RAG for composition
The three facts in the prompt: France for both questions (the two-hop answer is produced by the model from the text).

## Interpretation
- Injecting a residual into the residual stream works mechanically (B: the answer changes with layer and alpha).
- A residual that carries the answer must be computed where the answer information is present. In the question-independent
  setting it was not: facts inside the first window have zero residual, and residuals at later positions encode the
  document's own continuation, not the answer to a future question.
- Composition (two hops) did not emerge from summed residuals. RAG gives the answer because the text is in context.
