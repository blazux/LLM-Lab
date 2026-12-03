# What do residual connections change?

A residual addition combines a transformation's output with its input. With
input `x` and transformation `f`, the result is `x + f(x)`. Without that bypass,
the result is `f(x)`. Removing the addition does not remove the transformation's
weight matrices.

## Construct an ablation in chapters 11 and 14

Open **Curriculum**, then **11 — Train a deep network**. Chapter **14 — Compare
carefully** provides the comparison procedure. The direct Lab routes are
`#view=curriculum&chapter=11` and `#view=curriculum&chapter=14`.

1. Assemble and train the network with residual additions. Save its construction
   and recorded attempt.
2. Retain the recorded baseline attempt and edit a copy of its configuration in
   the same project. Each recorded attempt keeps its own graph. Keep the same
   data preparation, tokenizer, dimensions, seed and training budget.
3. For each attention or FFN residual addition, identify the projected
   transformation output `f(x)` and
   reconnect its downstream consumer directly to that output. Remove the bypass
   edge and addition after reconnecting the main path. Retain the normalization,
   attention and FFN operations and the token/position embedding sum; remove
   dangling connections.
4. Check dimensions and train this separate construction explicitly.
5. Select the completed attempts in **Compare training attempts**, then choose
   **Overlay and compare**. Inspect the recorded configuration and provenance
   checks before interpreting metric differences.

A matching seed helps reproducibility but does not prove that two different
constructions began with identical parameter tensors. Inspect initialization
metadata when available. Missing evidence remains unknown. Record any other
changed settings when discussing the ablation.

## Read the measurements

- Compare training and validation cross-entropy together. Lower training loss
  alone does not establish better performance on held-out examples.
- Inspect the gradient norm before clipping and the captured layer gradients.
  A larger norm alone does not establish worse learning.
- Compare actual continuations with identical prompts and generation settings.
  Text samples complement the held-out measurements rather than replacing them.
- Compare the consumed update/token budgets. A stopped or failed attempt
  describes only work that completed.

An advantage, a small difference or no clear difference is a measured outcome.
Repeat with other seeds before drawing broader conclusions about architectures.
Read the [Transformer explanation](https://www.thelastserver.com/understanding-ai/#tech-transformer)
for the surrounding attention and feed-forward blocks.
