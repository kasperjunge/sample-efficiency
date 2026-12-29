# Before the literature search

Recorded 28 December 2026 before this investigation, after E018. These are intuitions, not observations. They do not assume that human and model experience are equivalent.

1. Richer signals. Predict several consequences of a context. I expect the greatest benefit when an early decision constrains many later tokens. A competing explanation is that extra gradients encode topic frequency.
2. Consolidation. Revisit an experience in a different context after intervening learning. I expect an advantage over repeating the same window. Forgetting, correlation and extra compute could each explain apparent gains.
3. Adaptive selection. Prioritize material on which learning transfers to other examples. I expect raw surprise to overvalue noise. A simple random mixture might perform just as well.
4. Inductive bias. Give the learner a cheap way to represent recurring local structure. I expect a larger early advantage that may disappear when compared against a tuned architecture.
5. Reusable abstractions. Encourage the same prediction across different surface realizations of a relationship. I expect transfer to new combinations. Memorized fragments could masquerade as abstraction.

My initial bet is a combination of the first three. If the combination works, remove each part before attributing the gain. Seek a simpler first test with an adverse result that would change the next decision.
