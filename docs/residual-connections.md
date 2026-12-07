# What do residual connections change?

A residual addition keeps a transformation's input and adds its output. With
input `x` and transformation `f`, the result is `x + f(x)`. This gives the
information and gradients a path through a deep network alongside the learned
transformations.

## Learn the path in chapters 10 and 11

Open **Curriculum → 10 — Assemble a first transformer**
(`#view=curriculum&chapter=10`). Follow the connections around attention and
around the FFN, the small MLP inside the block. Each bypass and transformation
meet at an addition.

Chapter 11 repeats a complete block and follows gradients through the deeper
network. Its guided experiment keeps the residual paths. The captured gradient
norm is their overall size before clipping, the optional limit on that size.
A larger norm alone does not establish worse learning; read it with the loss
curves and the progress on validation text.

## Optional comparison in chapter 14

Chapter 14 introduces a controlled comparison: start from one reference, change
one factor and compare recorded conditions and results. Its guided experiment
changes the FFN activation. A separate residual experiment can use the same
comparison tools:

1. Keep a saved reference with residual additions and reuse its construction.
2. Retain the data, tokenizer, dimensions, random seed and training budget.
3. For an addition computing `x + f(x)`, connect its following operation directly
   to `f(x)`. Remove that addition and the bypass connection. Keep the attention,
   FFN and normalizations, and keep the sum of token and position embeddings.
4. Check the connections and train this separate construction.
5. Choose the reference in the chapter's comparison control and compare losses,
   budgets and configuration differences.

Removing an addition keeps the transformation's learned matrices, but changes
how information reaches later operations. Matching random seeds does not prove
that two different constructions started with identical weights.

Compare training and validation together. Lower training loss alone does not
establish better recognition of new examples. Repeat with other seeds before
drawing a broader conclusion about an architecture. A stopped or failed run
only measures the work it actually completed.
