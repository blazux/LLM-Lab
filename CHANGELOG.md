# Changelog

## Unreleased

- Added a 44-chapter curriculum with a concept diagram, guided experiment,
  explained observations, conclusion and optional variations for each chapter.
- Standardized chapters 1–4 on classic MNIST, with server-side training,
  image previews loaded on demand, training-image variations and repeatable
  drawing predictions with pixel, weight and contribution views.
- Focused chapter 2 on training curves and recorded weight updates; chapter 7
  now studies tokenization and reconstruction without training or generation.
- Added concrete vocabulary-dependent construction dimensions, graph selection
  for the settings panel, and access to training captures after text inspection.
- Separated optional changes from guided experiments: chapter 13 starts with a
  fixed update budget; chapter 15 introduces the SwiGLU gate; chapter 18 changes
  the attention window at fixed depth; chapter 22 varies balancing; chapter 32
  keeps final normalization when adding future-token training objectives.
- Simplified French and English instructions, field help, result labels and
  measurement reports, with short explanations of necessary technical terms.
- Added compact layer stacks for long decoder chains, with hybrid composition,
  preserved PLE/KV links and direct access to individual layers. Expanding or
  collapsing the view keeps the saved model and layer settings intact.
- Added a searchable brick library with explicit attention and FFN variants,
  mechanism silhouettes, typed connection colours and selection highlighting.
- Added interactive attention, per-layer embedding and Gated DeltaNet
  explanations. PLE navigation follows the graph's real nested connections;
  illustrative controls do not execute or modify the model.
- Expanded the Model canvas with a horizontal project workflow and collapsible
  library and inspector panels.
- Saved projects on the Lab server, with migration of existing browser projects,
  shared project links, visible save failures and protection against stale edits.
- Added a reproducible small Qwen4-preview preparation example, a bounded
  English/French corpus helper and a 204.6M-parameter training recipe.
- Revised dataset suggestions by language and training stage, with explicit
  document budgets, mixing, compatible formats and corrected post-training defaults.
- Saved training completion and its final history event in one transaction, and
  kept failed-run indicators visible after model edits.
- Prevented late graph-movement callbacks from discarding newer layer settings
  or restoring deleted connections.
- Fixed model ZIP export from reproducible source archives and updated locked
  frontend dependencies to resolve reported security advisories.
- Fixed explicit checkpoint import to restore the browser project's model and
  training configuration, including optional optimizer and checkpointing flags.
- Fixed preference and prompt extraction without fabricated training examples,
  and aligned initial recipe evaluation with document-boundary masks.
- Added before/after validation measurements and fixed-prompt generations, durable
  histories and honest interrupted/stopped states after reopening the interface.
- Added reusable A/B comparison with configuration differences and checks for
  data, tokenizer, initialization, training settings and execution environment.
- Recorded real pre-clipping gradient norms and before/after protocol fingerprints.
- Linked the guided paths to Understanding AI and added settings import from the
  English and French site without starting an experiment automatically.

## 1.0.0-rc.1 — 2026-10-19

Release candidate for the dense pretraining workflow. See the
[capability guide](docs/capabilities.md) for supported and experimental features.

- Executable graphical assemblies: connections determine the trained model;
  validation identifies incompatible ports, dimensions and disconnected layers.
- English workshop with standard Transformer terminology, bottom-to-top flow,
  editable architecture templates and global/local sizing.
- Guided pretraining sources, document ranges, held-out validation and token budgets.
- Durable run registry, replayable curves/logs, isolated run selection and safe
  checkpoint resume into a new folder. Multiple viewers keep independent cursors.
- Language perplexity excludes auxiliary objectives and z-loss; historical
  metrics retain their original definition.
- Checkpoint-based generation, local Hugging Face export and private Hub sharing.
- Fixed modern exported models' nonpersistent rotary and PLE scaling buffers,
  stale inference caches after checkpoint replacement, and static path traversal.
- Updated frontend dependencies, including Axios/UUID and Tailwind 4
  with the dedicated PostCSS plugin. Existing custom theme is retained.
- Reproducible CPU/CUDA setup, constrained dependencies, CI checks, source release
  manifest, container distribution and short architecture qualification/profiling.
- Dense pretraining is the stable candidate path. Modern text hybrids/MoE, SFT,
  policy optimization, full-model compilation and optional accelerator kernels
  remain experimental. No pretrained-quality or 1B throughput guarantee.

### Migration

Back up the run database and checkpoint folders before upgrading. Old CLI
checkpoints can be imported through Run; curves that were never persisted cannot
be reconstructed. New language CE cannot be compared directly with legacy total
objective perplexity. Exact optimizer/data resume requires a supported checkpoint
and the same recipe, corpus and execution environment.

Re-export modern checkpoints with this version to receive the deterministic-buffer
fix. Existing export folders vendor their own runtime and are not updated by
upgrading LLM-Lab. Exports require the declared Transformers version and
`trust_remote_code=True`. Assembly generation currently supports unpadded
sequences and recomputes prefixes. Changing tokenizer, graph or vocabulary starts
a new experiment; it is not an exact resume.
