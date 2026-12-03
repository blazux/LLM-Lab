# Changelog

## Unreleased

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
- Fixed explicit checkpoint import to restore the browser project's model and
  training configuration, including optional optimizer and checkpointing flags.
- Fixed preference and prompt extraction without fabricated training examples,
  and aligned initial recipe evaluation with document-boundary masks.
- Added a dedicated Learn hub with discovery and architecture paths, objectives
  and prerequisites. The project home focuses on creating and managing models;
  experiment links and checkpoint shortcuts remain available.
- Added a context-and-attention experiment with prompt comparisons, position-wise
  predictions, recorded attention maps and input-vector inspection. Discovery
  navigation now connects prediction, learning and context; residual connections
  remain available under architecture exploration.
- Added checkpoint-based sampling exploration with next-token probabilities,
  temperature/top-k/top-p controls, recorded steps and continuation comparison.
- Added two guided experiments: small-model learning and residual connections,
  with explicit CPU/CUDA selection, bounded training budgets and supplied data.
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
