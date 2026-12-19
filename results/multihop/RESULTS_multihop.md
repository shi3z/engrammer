# Unknown-question multi-hop reasoning from question-independent memory (Qwen4-35B-A3B, Q4, llama.cpp)

## Setup
- Document (8,146 tokens, fictional names only): the four facts are at the start (tokens 0-40), outside the student window.
  Later passages (tokens ~6,490-6,540) mention Mira Sollen, Varnex Group and Kelbrin, but not the facts' conclusions.
  - Fact 1: Mira Sollen works for Varnex Group.
  - Fact 2: Varnex Group is headquartered in Kelbrin.
  - Fact 3: Kelbrin is in the country of Ostra.
  - Fact 4: The capital of Ostra is Velde.
- Teacher: the full 8,146-token document plus the question.
- Student: the last 26 lines of the document (about 550 tokens, no facts and no later mentions).
- Memory: hidden residual h_teacher(position p) - h_student(window of 512 tokens before p), layers 10/20/30/39,
  built from the document alone (no question). 8,467 positions, about 12 minutes.
- Questions: 40 (4 hops x 10 unseen phrasings). Gold answers are used only for scoring. Positions for injection are
  selected by the entity names in the question (keyword match), not by the answer.

## Results (exact match, 10 questions per hop)
| Condition | 1-hop | 2-hop | 3-hop | 4-hop |
|---|---|---|---|---|
| Teacher 8K (long context) | 1.0 | 1.0 | 1.0 | 1.0 |
| Keyword RAG (sentences with the entity names in the prompt) | 1.0 | 1.0 | 1.0 | 0.9 |
| Student 512 (no memory) | 0.0 | 0.0 | 0.0 | 0.0 |
| Hidden residual, 8 positions summed, layer 39, alpha 0.5 / 1 / 2 | 0.0 | 0.0 | 0.0 | 0.0 |
| Multi-layer (10, 20, 30, 39), alpha 1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Layer 39 at every answer step, alpha 1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Normalized residual, one position, layer 39, alpha 0.1-1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Control: non-entity positions (3000-7000), layer 39, alpha 1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Oracle (same question's teacher residual, layer 39, alpha 1), 1 question per hop | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |

The Oracle row is a technical ceiling only: it uses the teacher run on the same question and is not context compression.

## Why the memory fails (quantitative)
- Residual norm at the later mention positions (layer 39): 27-73. Control positions: 45-128. Fact positions
  (0-40): 0.1-15 (the window already covers them, so the residual is small).
- Injection does change the text. With 8 positions summed at layer 39, 57% of answers change at alpha 0.5 and 100% at
  alpha 1-2. With a single position at alpha 0.1-0.25, 0% change: the perturbation is below the decision threshold.
- The changed answers are not correct. They are garbled tokens ("plexa", "libed", "Veldeprua") or generic "no mention" replies.
  The non-entity control gives the same kind of disruption, so the change is generic perturbation, not retrieved content.
- Conclusion: the residual at a later mention position encodes the document's own continuation, not the fact chain
  (Mira -> Varnex -> Kelbrin -> Ostra -> Velde). Summing residuals does not compose the chain, and a residual at a
  single step does not carry the answer for an unseen question.

## Not done
- External K/V memory, quantization, low-rank compression, Engramer-style address prediction, and the temporal-update test.
- Automatic (non-keyword) retrieval, 200+ questions per condition, multiple seeds.
