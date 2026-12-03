import type { DatasetEntry } from '../types'

export interface CorpusChoice {
  id: string
  title: string
  language: string
  purpose: string
  size: string
  quality: string
  limitation: string
  license: string
  source: DatasetEntry
  validationSplit?: string
}

// Dataset cards and Hub configurations checked on 2026-11-20.
// Published corpus sizes are context, never the amount a run must consume.
export const PRETRAINING_CORPORA: CorpusChoice[] = [
  {
    id: 'stories', title: 'TinyStories', language: 'English', purpose: 'First experiment',
    size: 'About 2.1M training stories', license: 'CDLA-Sharing 1.0',
    quality: 'Short synthetic stories with a simple vocabulary for observing next-token learning at a small scale.',
    limitation: 'Narrow vocabulary and subject matter. Success here does not imply general knowledge or assistant skills.',
    source: { name: 'roneneldan/TinyStories', split: 'train', revision: 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64' },
    validationSplit: 'validation',
  },
  {
    id: 'web-edu', title: 'FineWeb-Edu', language: 'English', purpose: 'General language and knowledge',
    size: '10B-token sample selected; full release about 1.3T tokens', license: 'ODC-By 1.0',
    quality: 'Web pages selected by an educational-quality classifier. A useful starting point for a broader English model.',
    limitation: 'Educational scores are a proxy for quality. Web noise remains; meaningful general capabilities require much more compute than a short test.',
    source: { name: 'HuggingFaceFW/fineweb-edu', subset: 'sample-10BT', split: 'train', revision: '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9' },
  },
  {
    id: 'french', title: 'FineWeb2 · French', language: 'French', purpose: 'Learn from French text',
    size: 'Large French web corpus; streamed on demand', license: 'ODC-By 1.0',
    quality: 'Language-specific filtering and deduplication of web text. The fra_Latn configuration selects French.',
    limitation: 'Broad web text, not an educational-only selection. Use a tokenizer that represents French efficiently.',
    source: { name: 'HuggingFaceFW/fineweb-2', subset: 'fra_Latn', split: 'train', revision: 'af9c13333eb981300149d5ca60a8e9d659b276b9' },
    validationSplit: 'test',
  },
  {
    id: 'textbooks', title: 'Cosmopedia v2', language: 'English', purpose: 'Educational synthetic text',
    size: 'About 39M documents', license: 'ODC-By 1.0 (repository metadata)',
    quality: 'Synthetic textbooks, stories and articles used in the SmolLM corpus. Useful for studying an educational-data mixture.',
    limitation: 'Generated text can repeat patterns and factual errors. It is not a verified reference library.',
    source: { name: 'HuggingFaceTB/smollm-corpus', subset: 'cosmopedia-v2', split: 'train', revision: '3ba9d605774198c5868892d7a8deda78031a781f' },
  },
  {
    id: 'math', title: 'OpenWebMath', language: 'English', purpose: 'Explore mathematical text',
    size: 'About 14.7B tokens', license: 'ODC-By 1.0; underlying content licenses still apply',
    quality: 'Filtered mathematical web text with LaTeX preserved. Useful as a specialist corpus or mixture component.',
    limitation: 'Not a set of verified solutions. Start with a general corpus before experimenting with sampling weights.',
    source: { name: 'open-web-math/open-web-math', split: 'train', revision: 'fde8ef8de2300f5e778f56261843dab89f230815' },
  },
]

export function corpusSources(choice: CorpusChoice, trainDocuments?: number) {
  const base = { ...choice.source, text_field: choice.source.text_field || 'text' }
  return {
    datasets: [{ ...base, skip: choice.validationSplit ? 0 : 512, ...(trainDocuments ? { take: trainDocuments } : {}) }],
    validation_datasets: [{ ...base, split: choice.validationSplit ?? base.split, take: 512 }],
  }
}

export const TRAINING_DOCUMENT_BUDGETS = [
  { documents: 2000, label: '2,000 · pipeline check' },
  { documents: 40000, label: '40,000 · initial experiment' },
  { documents: 200000, label: '200,000 · larger sample' },
] as const

export interface PostTrainingCorpus {
  id: string
  title: string
  language: string
  purpose: string
  size: string
  description: string
  schema: string
  license: string
  limitation: string
  source: DatasetEntry
}
export const SFT_CORPORA: PostTrainingCorpus[] = [
  {
    id: 'smol-smoltalk', title: 'Smol-SmolTalk', language: 'English', purpose: 'Instruction-following demonstrations',
    size: '460,341 training conversations', license: 'Apache 2.0',
    description: 'A mixture of synthetic instruction and conversation examples used for small-model supervised fine-tuning.',
    schema: 'messages: a list of role/content messages',
    limitation: 'Generated demonstrations can contain errors. SFT adapts an existing model; it does not replace pretraining.',
    source: { name: 'HuggingFaceTB/smol-smoltalk', subset: 'default', split: 'train' },
  },
  {
    id: 'ultrachat', title: 'UltraChat 200k', language: 'English', purpose: 'Multi-turn conversation demonstrations',
    size: '207,865 conversations in train_sft', license: 'MIT',
    description: 'Filtered synthetic conversations with several user and assistant turns.',
    schema: 'messages: a list of role/content messages',
    limitation: 'Synthetic conversations are not verified answers. Inspect examples and choose a context length that fits the turns selected for training.',
    source: { name: 'HuggingFaceH4/ultrachat_200k', subset: 'default', split: 'train_sft' },
  },
]
export const PREFERENCE_CORPORA: PostTrainingCorpus[] = [
  {
    id: 'hh-rlhf', title: 'HH-RLHF', language: 'English', purpose: 'Helpful and harmless response preferences',
    size: '160,800 training preference pairs', license: 'MIT',
    description: 'Chosen and rejected conversation strings collected for helpfulness and harmlessness comparisons.',
    schema: 'chosen/rejected: full conversation strings with Human/Assistant role markers',
    limitation: 'These judgments reflect the collection tasks and annotators. They are not a general measure of response quality.',
    source: { name: 'Anthropic/hh-rlhf', split: 'train' },
  },
]
export const PROMPT_CORPORA: PostTrainingCorpus[] = [
  {
    id: 'ultrachat-prompts', title: 'UltraChat prompts', language: 'English', purpose: 'Prompts for reward-scored generation',
    size: '256,032 prompts in train_gen', license: 'MIT',
    description: 'Use the initial prompt column; PPO or GRPO generates new responses and scores them with the configured reward model.',
    schema: 'prompt: a nonempty string',
    limitation: 'A reward model and a trained policy checkpoint are required. Reward scores can favor behavior that differs from the intended task.',
    source: { name: 'HuggingFaceH4/ultrachat_200k', subset: 'default', split: 'train_gen' },
  },
]
