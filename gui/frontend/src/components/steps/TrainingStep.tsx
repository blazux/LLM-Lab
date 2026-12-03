import { useProjectLocale } from '../../content/project-copy'
import { useId, useState } from 'react'
import { ChevronDown, ChevronRight, MemoryStick } from 'lucide-react'
import type { TrainingConfig, SFTConfig, RLHFConfig, ProjectType, ModelConfig, TransformerConfig } from '../../types'
import { estimateTrainMemory, fmtParams } from '../../utils/estimate'

// ─── Shared primitives ────────────────────────────────────────────────────────

function FormSection({ title, learn, children }: { title: string; learn?: string; children: React.ReactNode }) {
  const { tr } = useProjectLocale()
  const [showLearn, setShowLearn] = useState(false)
  return (
    <div>
      <div className="flex items-center gap-3 mb-3">
        <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">{title}</span>
        <div className="flex-1 h-px bg-slate-800" />
        {learn && (
          <button
            type="button"
            onClick={() => setShowLearn(!showLearn)}
            className={`text-[10px] px-2 py-0.5 rounded-full border transition-colors ${
              showLearn
                ? 'text-emerald-400 border-emerald-500/40 bg-emerald-500/10'
                : 'text-slate-500 border-slate-700 hover:text-slate-300'
            }`}
          >
            {showLearn ? tr('hide') : tr('what is this?')}
          </button>
        )}
      </div>
      {learn && showLearn && (
        <p className="text-xs text-slate-400 leading-relaxed bg-slate-800/40 border border-slate-700/60 rounded-lg px-3 py-2 mb-3">
          {tr(learn)}
        </p>
      )}
      <div className="space-y-3">{children}</div>
    </div>
  )
}

const SECTION_LEARN = {
  optimizer: 'The optimizer converts gradients into parameter updates. AdamW uses moving averages and weight decay; Muon, Lion and Sophia use different update rules. Compare them with recorded data, rates and budgets.',
  scheduler: 'The schedule changes the learning rate during training. Warmup gradually raises it from zero. Cosine and linear schedules then reduce it; WSD includes a constant plateau before the final decay.',
  loss: 'Cross-entropy measures errors in next-token prediction. Language perplexity is its exponential, excluding auxiliary losses. Optional z-loss penalizes large logits. MAXIS approximates the full softmax with sampled negative candidates; compare its objective separately.',
  loop: 'The effective batch is batch size times gradient accumulation. Several small batches contribute to one weight update. In pretraining, the step budget counts these updates. Document masks can prevent attention between packed documents.',
  algorithm: 'DPO learns from preferred and rejected responses relative to a frozen reference. PPO and GRPO generate responses and use a reward model. PPO also trains a value estimate; GRPO compares rewards within a group of responses.',
  generation: 'PPO and GRPO generate responses to dataset prompts during training. Temperature, top-k and top-p control those draws. The new-token budget bounds response length and influences training time and memory use.',
} as const

function InputField({
  label,
  type = 'text',
  value,
  onChange,
  hint,
  min,
  max,
  step,
  placeholder,
}: {
  label: string
  type?: 'text' | 'number' | 'float'
  value: string | number
  onChange: (v: string | number) => void
  hint?: string
  min?: number
  max?: number
  step?: number
  placeholder?: string
}) {
  const fieldId = useId()
  return (
    <div className="flex items-center gap-3">
      <label htmlFor={fieldId} className="text-sm text-slate-400 w-44 flex-none">{label}</label>
      <div className="flex-1">
        <input
          id={fieldId}
          type="number"
          value={value}
          onChange={(e) => {
            if (type === 'float') onChange(parseFloat(e.target.value) || 0)
            else if (type === 'number') onChange(parseInt(e.target.value) || 0)
            else onChange(e.target.value)
          }}
          min={min}
          max={max}
          step={step ?? (type === 'float' ? 0.0001 : 1)}
          placeholder={placeholder}
          className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-slate-100 focus:outline-hidden focus:border-accent text-sm"
        />
        {hint && <p className="text-xs text-slate-600 mt-1">{hint}</p>}
      </div>
    </div>
  )
}

function SelectField({
  label,
  value,
  onChange,
  options,
  hint,
}: {
  label: string
  value: string
  onChange: (v: string) => void
  options: { value: string; label: string }[]
  hint?: string
}) {
  const { tr } = useProjectLocale()
  const fieldId = useId()
  return (
    <div className="flex items-center gap-3">
      <label htmlFor={fieldId} className="text-sm text-slate-400 w-44 flex-none">{label}</label>
      <div className="flex-1">
        <select
          id={fieldId}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-slate-100 focus:outline-hidden focus:border-accent text-sm appearance-none"
        >
          {options.map((o) => (
            <option key={o.value} value={o.value}>{tr(o.label)}</option>
          ))}
        </select>
        {hint && <p className="text-xs text-slate-600 mt-1">{hint}</p>}
      </div>
    </div>
  )
}

function ToggleField({
  label,
  value,
  onChange,
}: {
  label: string
  value: boolean
  onChange: (v: boolean) => void
}) {
  const fieldId = useId()
  return (
    <div className="flex items-center gap-3">
      <label htmlFor={fieldId} className="text-sm text-slate-400 w-44 flex-none">{label}</label>
      <button
          id={fieldId}
        role="switch" aria-checked={value}
        type="button"
        onClick={() => onChange(!value)}
        className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors focus:outline-hidden ${
          value ? 'bg-accent' : 'bg-slate-700'
        }`}
      >
        <span
          className={`inline-block h-4 w-4 transform rounded-full bg-white shadow transition-transform ${
            value ? 'translate-x-4' : 'translate-x-0'
          }`}
        />
      </button>
    </div>
  )
}

function TextField({
  label,
  value,
  onChange,
  placeholder,
  hint,
}: {
  label: string
  value: string
  onChange: (v: string) => void
  placeholder?: string
  hint?: string
}) {
  const fieldId = useId()
  return (
    <div className="flex items-center gap-3">
      <label htmlFor={fieldId} className="text-sm text-slate-400 w-44 flex-none">{label}</label>
      <div className="flex-1">
        <input
          id={fieldId}
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-slate-100 focus:outline-hidden focus:border-accent text-sm placeholder-slate-600"
        />
        {hint && <p className="text-xs text-slate-600 mt-1">{hint}</p>}
      </div>
    </div>
  )
}

function AdvancedSection({ children }: { children: React.ReactNode }) {
  const { tr } = useProjectLocale()
  const [open, setOpen] = useState(false)
  return (
    <div className="border border-slate-800 rounded-lg overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-2 px-3 py-2 text-left text-xs text-slate-500 hover:text-slate-400 hover:bg-slate-800/30 transition-colors"
      >
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        <span className="uppercase tracking-wider font-semibold">{tr("Advanced")}</span>
      </button>
      {open && (
        <div className="px-3 pb-3 pt-1 space-y-3 border-t border-slate-800">
          {children}
        </div>
      )}
    </div>
  )
}

// ─── Memory estimate panel ────────────────────────────────────────────────────

function MemoryPanel({ model, config, projectType }: {
  model: ModelConfig
  config: TrainingConfig
  projectType: ProjectType
}) {
  const { tr } = useProjectLocale()
  const isPretrain = projectType === 'pretrain'
  const sft = config as SFTConfig
  const rlhf = config as RLHFConfig
  const cfg = model as TransformerConfig

  const est = estimateTrainMemory(cfg, {
    masterWeights: isPretrain,
    batchSize: config.batch_size,
    // the pretrain loop always checkpoints activations; SFT/RLHF do not
    gradientCheckpointing: isPretrain,
    optimizer: config.optimizer,
    useLora: !isPretrain && (sft.use_lora ?? false),
    loraR: sft.lora_r ?? 8,
  })

  const rows: [string, number][] = [
    [isPretrain ? 'Model weights (fp32)' : 'Model weights (bf16)', est.weightsGB],
    ['Gradients', est.gradsGB],
    ['Optimizer states (fp32)', est.optimizerGB],
    ['Activations', est.activationsGB],
    ['Logits + loss (vocab)', est.logitsGB],
    ['CUDA overhead', est.overheadGB],
  ]
  const maxRow = Math.max(...rows.map(([, v]) => v), 1e-9)

  // Token budget (pretrain only — max_steps counts optimizer updates)
  const tokensPerStep = config.batch_size * config.gradient_accumulation_steps * (cfg.max_seq_len - 1)
  const totalTokens = config.max_steps * tokensPerStep
  const ratio = totalTokens / Math.max(est.params, 1)

  const tips: string[] = []
  if (est.logitsGB / est.totalGB > 0.35) {
    tips.push(
      `${tr('The vocabulary dominates the logits memory:')} ${fmtParams(cfg.vocab_size)} ${tr('tokens. Compare a smaller tokenizer or the sampled loss with its own evaluation protocol.')}`
    )
  }
  if (est.activationsGB / est.totalGB > 0.35 && config.batch_size > 1) {
    tips.push(
      'Activations dominate: lower batch_size and raise grad_accum_steps — same effective batch, less VRAM.'
    )
  }


  return (
    <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-4">
      <div className="flex items-center gap-2 mb-1">
        <MemoryStick size={14} className="text-accent" />
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">{tr("Estimated GPU memory")}</span>
        <span className="ml-auto text-base font-bold text-slate-100">~{est.totalGB.toFixed(1)}{tr(" GB")}</span>
      </div>
      <p className="text-[11px] text-slate-600 mb-3">
        {fmtParams(est.params)}{tr(" params ")}{est.trainableParams !== est.params && <> ({fmtParams(est.trainableParams)}{tr(' trainable with LoRA')})</>}
        {' '}{tr("· batch ")}{config.batch_size}{tr(" × seq ")}{cfg.max_seq_len}{tr(" · indicative ±20% ")}{!isPretrain && tr(' · based on the Model step config')}
      </p>
      <div className="space-y-1.5">
        {rows.map(([label, gb]) => (
          <div key={label} className="flex items-center gap-2 text-[11px]">
            <span className="w-40 flex-none text-slate-500">{tr(label)}</span>
            <div className="flex-1 h-1.5 bg-slate-900 rounded-full overflow-hidden">
              <div className="h-full bg-accent/60 rounded-full" style={{ width: `${(gb / maxRow) * 100}%` }} />
            </div>
            <span className="w-14 flex-none text-right text-slate-400">{gb >= 0.1 ? gb.toFixed(1) : gb.toFixed(2)}{tr(" GB")}</span>
          </div>
        ))}
      </div>

      {isPretrain && (
        <div className="mt-3 pt-3 border-t border-slate-700/60 grid grid-cols-3 gap-2 text-center">
          <div>
            <div className="text-[10px] text-slate-600 uppercase tracking-wider">{tr("Tokens / step")}</div>
            <div className="text-xs font-semibold text-slate-300">{fmtParams(tokensPerStep)}</div>
          </div>
          <div>
            <div className="text-[10px] text-slate-600 uppercase tracking-wider">{tr("Total tokens")}</div>
            <div className="text-xs font-semibold text-slate-300">{fmtParams(totalTokens)}</div>
          </div>
          <div>
            <div className="text-[10px] text-slate-600 uppercase tracking-wider">{tr("Tokens / param")}</div>
            <div className="text-xs font-semibold text-slate-300">
              {ratio >= 100 ? Math.round(ratio) : ratio.toFixed(1)}
            </div>
          </div>
        </div>
      )}

      {projectType === 'rlhf' && (
        <p className="mt-3 pt-3 border-t border-slate-700/60 text-[11px] text-slate-500 leading-relaxed">
          {rlhf.algorithm === 'ppo' &&
            tr('PPO also needs a frozen reference, a value head and a reward model; their allocations add to this estimate.')}
          {rlhf.algorithm === 'dpo' &&
            tr('DPO adds a frozen bf16 reference copy of the model — budget roughly +') }
          {rlhf.algorithm === 'dpo' && <> {est.weightsGB.toFixed(1)} {tr('GB')}.</>}
          {(rlhf.algorithm === 'grpo' || !rlhf.algorithm) &&
            <>{tr('GRPO generates')} {rlhf.group_size ?? 4} {tr('responses per prompt, plus the reward-model computation.')}</>}
        </p>
      )}

      {tips.length > 0 && (
        <div className="mt-3 pt-3 border-t border-slate-700/60 space-y-1.5">
          {tips.map((t, i) => (
            <p key={i} className="text-[11px] text-slate-400 leading-relaxed flex gap-1.5">
              <span className="text-amber-400 flex-none">💡</span>
              <span>{tr(t)}</span>
            </p>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── TrainingStep ─────────────────────────────────────────────────────────────

interface Props {
  projectType: ProjectType
  modelConfig: ModelConfig
  config: TrainingConfig
  onChange: (cfg: TrainingConfig) => void
}

export default function TrainingStep({ projectType, modelConfig, config, onChange }: Props) {
  const { tr } = useProjectLocale()
  const isSFT = projectType === 'sft' || projectType === 'rlhf'
  const isRLHF = projectType === 'rlhf'
  const sft = config as SFTConfig
  const rlhf = config as RLHFConfig

  function set<K extends keyof TrainingConfig>(key: K, val: TrainingConfig[K]) {
    onChange({ ...config, [key]: val })
  }

  function setSFT<K extends keyof SFTConfig>(key: K, val: SFTConfig[K]) {
    onChange({ ...config, [key]: val } as SFTConfig)
  }

  function setRLHF<K extends keyof RLHFConfig>(key: K, val: RLHFConfig[K]) {
    onChange({ ...config, [key]: val } as RLHFConfig)
  }

  const algo = rlhf.algorithm ?? 'grpo'

  return (
    <div className="space-y-6 max-w-2xl overflow-y-auto pr-2" style={{ maxHeight: 'calc(100vh - 200px)' }}><p className="text-xs leading-6 text-slate-400">{tr('Choose the objective, optimizer and update budget, then monitor training and validation together.')} <a className="text-accent underline" href={isRLHF ? '#view=curriculum&chapter=40' : isSFT ? '#view=curriculum&chapter=38' : '#view=curriculum&chapter=13'}>{tr('Review the training method')}</a></p>

      {/* Live memory estimate — reacts to batch_size / optimizer / LoRA */}
      <MemoryPanel model={modelConfig} config={config} projectType={projectType} />

      {/* SFT-specific: checkpoint & LoRA */}
      {isSFT && (
        <>
          <FormSection title={tr("Checkpoint")}>
            <TextField
              label={tr("policy_checkpoint")}
              value={sft.policy_checkpoint || ''}
              onChange={(v) => setSFT('policy_checkpoint', v)}
              placeholder={tr("/app/data/checkpoint_step_10000.pt")}
              hint={tr("Path to the pretrained model checkpoint")}
            />
          </FormSection>

          {isRLHF && (
            <>
              <FormSection title={tr("Algorithm")} learn={SECTION_LEARN.algorithm}>
                <SelectField
                  label={tr("algorithm")}
                  value={algo}
                  onChange={(v) => setRLHF('algorithm', v as RLHFConfig['algorithm'])}
                  options={[
                    { value: 'grpo', label: tr('GRPO — group-relative (DeepSeek-R1)') },
                    { value: 'dpo', label: tr('DPO — direct preference optimization') },
                    { value: 'ppo', label: tr('PPO — classic RLHF') },
                  ]}
                  hint={tr("DPO needs chosen/rejected pairs; PPO and GRPO need prompts + a reward model")}
                />
                {(algo === 'ppo' || algo === 'grpo') && (
                  <TextField
                    label={tr("reward_model_name")}
                    value={rlhf.reward_model_name ?? ''}
                    onChange={(v) => setRLHF('reward_model_name', v)}
                    placeholder={tr("OpenAssistant/reward-model-deberta-v3-large-v2")}
                    hint={tr("HuggingFace model that scores generated responses")}
                  />
                )}
                {algo === 'ppo' && (
                  <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
                    <InputField label={tr("ppo_epochs")} type="number" value={rlhf.ppo_epochs ?? 4} onChange={(v) => setRLHF('ppo_epochs', v as number)} hint={tr("Optimization passes over each rollout batch")} />
                    <InputField label={tr("clip_range")} type="float" value={rlhf.clip_range ?? 0.2} onChange={(v) => setRLHF('clip_range', v as number)} step={0.01} hint={tr("PPO ratio clip — keeps the policy close to its rollout version")} />
                    <InputField label={tr("vf_coef")} type="float" value={rlhf.vf_coef ?? 0.1} onChange={(v) => setRLHF('vf_coef', v as number)} step={0.01} hint={tr("Value-network loss weight")} />
                    <InputField label={tr("gamma")} type="float" value={rlhf.gamma ?? 1.0} onChange={(v) => setRLHF('gamma', v as number)} step={0.01} hint={tr("Discount factor. 1.0 for text (no time preference)")} />
                    <InputField label={tr("gae_lambda")} type="float" value={rlhf.gae_lambda ?? 0.95} onChange={(v) => setRLHF('gae_lambda', v as number)} step={0.01} hint={tr("GAE advantage smoothing")} />
                  </div>
                )}
                {algo === 'dpo' && (
                  <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
                    <InputField label={tr("beta")} type="float" value={rlhf.clip_range ?? 0.2} onChange={(v) => setRLHF('clip_range', v as number)} step={0.01} hint={tr("Strength of the preference objective relative to the reference model")} />
                    <TextField
                      label={tr("reference_checkpoint")}
                      value={rlhf.reference_checkpoint ?? ''}
                      onChange={(v) => setRLHF('reference_checkpoint', v)}
                      placeholder={tr("(empty = frozen copy of policy_checkpoint)")}
                      hint={tr("Frozen model DPO regularizes against")}
                    />
                  </div>
                )}
                {algo === 'grpo' && (
                  <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
                    <InputField label={tr("group_size")} type="number" value={rlhf.group_size ?? 4} onChange={(v) => setRLHF('group_size', v as number)} min={2} hint={tr("Responses generated per prompt — the group mean reward is the baseline")} />
                    <SelectField
                      label={tr("importance_level")}
                      value={rlhf.grpo_importance_level ?? 'token'}
                      onChange={(v) => setRLHF('grpo_importance_level', v as RLHFConfig['grpo_importance_level'])}
                      options={[
                        { value: 'token', label: tr('token — classic GRPO') },
                        { value: 'sequence', label: tr('sequence — GSPO (Qwen3)') },
                      ]}
                    />
                    <InputField
                      label={tr("clip_higher")}
                      type="float"
                      value={rlhf.grpo_clip_higher ?? ''}
                      onChange={(v) => setRLHF('grpo_clip_higher', v === 0 ? '' : (v as number))}
                      step={0.01}
                      placeholder={tr("(empty = unclipped legacy GRPO)")}
                      hint={tr("Asymmetric upper ratio bound, for example 0.28")}
                    />
                    <ToggleField label={tr("dynamic_sampling")} value={rlhf.grpo_dynamic_sampling ?? false} onChange={(v) => setRLHF('grpo_dynamic_sampling', v)} />
                    <InputField label={tr("grpo_temperature")} type="float" value={rlhf.grpo_temperature ?? 1.0} onChange={(v) => setRLHF('grpo_temperature', v as number)} step={0.05} hint={tr("Sampling temperature inside each group")} />
                  </div>
                )}
              </FormSection>

              {(algo === 'ppo' || algo === 'grpo') && (
                <FormSection title={tr("Generation")} learn={SECTION_LEARN.generation}>
                  <InputField label={tr("max_new_tokens")} type="number" value={rlhf.max_new_tokens ?? 128} onChange={(v) => setRLHF('max_new_tokens', v as number)} min={1} hint={tr("Rollout length — drives step time and VRAM")} />
                  <InputField label={tr("temperature")} type="float" value={rlhf.temperature ?? 1.0} onChange={(v) => setRLHF('temperature', v as number)} step={0.05} />
                  <InputField label={tr("top_k")} type="number" value={rlhf.top_k ?? 0} onChange={(v) => setRLHF('top_k', v as number)} min={0} hint={tr("0 = disabled")} />
                  <InputField label={tr("top_p")} type="float" value={rlhf.top_p ?? 1.0} onChange={(v) => setRLHF('top_p', v as number)} step={0.05} min={0} max={1} hint={tr("1.0 = disabled")} />
                </FormSection>
              )}
            </>
          )}

          <FormSection title={tr("LoRA")}>
            <ToggleField label={tr("use_lora")} value={sft.use_lora || false} onChange={(v) => setSFT('use_lora', v)} />
            {sft.use_lora && (
              <>
                <SelectField
                  label={tr("lora_preset")}
                  value={sft.lora_preset || 'attention_only'}
                  onChange={(v) => setSFT('lora_preset', v as SFTConfig['lora_preset'])}
                  options={[
                    { value: 'minimal', label: tr('Minimal') },
                    { value: 'attention_only', label: tr('Attention Only') },
                    { value: 'ffn_only', label: tr('FFN Only') },
                    { value: 'all', label: tr('All Layers') },
                    { value: 'custom', label: tr('Custom') },
                  ]}
                />
                <InputField label={tr("lora_r")} type="number" value={sft.lora_r || 8} onChange={(v) => setSFT('lora_r', v as number)} hint={tr("LoRA rank")} />
                <InputField label={tr("lora_alpha")} type="number" value={sft.lora_alpha || 16} onChange={(v) => setSFT('lora_alpha', v as number)} />
                <InputField label={tr("lora_dropout")} type="float" value={sft.lora_dropout || 0.05} onChange={(v) => setSFT('lora_dropout', v as number)} step={0.01} min={0} max={1} />
              </>
            )}
          </FormSection>
        </>
      )}

      {/* Optimizer */}
      <FormSection title={tr("Optimizer")} learn={SECTION_LEARN.optimizer}>
        <SelectField
          label={tr("optimizer")}
          value={config.optimizer}
          onChange={(v) => set('optimizer', v as TrainingConfig['optimizer'])}
          options={[
            { value: 'adamw', label: 'AdamW' },
            { value: 'muon', label: 'Muon' },
            { value: 'lion', label: 'Lion' },
            { value: 'sophia', label: 'Sophia' },
          ]}
        />

        {/* lr vs learning_rate for SFT */}
        {isSFT ? (
          <InputField
            label={tr("learning_rate")}
            type="float"
            value={sft.learning_rate ?? 5e-6}
            onChange={(v) => setSFT('learning_rate', v as number)}
            step={1e-7}
            hint={tr("Learning rate for supervised adaptation")}
          />
        ) : (
          <InputField label={tr("lr")} type="float" value={config.lr} onChange={(v) => set('lr', v as number)} step={1e-5} hint={tr("Scale of parameter updates. Compare rates using the same data and update budget.")} />
        )}
        <InputField label={tr("weight_decay")} type="float" value={config.weight_decay} onChange={(v) => set('weight_decay', v as number)} step={0.01} hint={tr("Weight decay strength. Zero disables this penalty.")} />

        {isSFT ? (
          <InputField label={tr("max_grad_norm")} type="float" value={sft.max_grad_norm ?? 1.0} onChange={(v) => setSFT('max_grad_norm', v as number)} step={0.1} />
        ) : (
          <InputField label={tr("grad_clip")} type="float" value={config.grad_clip} onChange={(v) => set('grad_clip', v as number)} step={0.1} hint={tr("Maximum gradient norm before the parameter update.")} />
        )}

        {/* Optimizer-specific params */}
        {config.optimizer === 'adamw' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("adamw_beta1")} type="float" value={config.adamw_beta1} onChange={(v) => set('adamw_beta1', v as number)} step={0.001} />
            <InputField label={tr("adamw_beta2")} type="float" value={config.adamw_beta2} onChange={(v) => set('adamw_beta2', v as number)} step={0.001} />
            <InputField label={tr("adamw_eps")} type="float" value={config.adamw_eps} onChange={(v) => set('adamw_eps', v as number)} step={1e-9} />
          </div>
        )}
        {config.optimizer === 'muon' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("muon_momentum")} type="float" value={config.muon_momentum} onChange={(v) => set('muon_momentum', v as number)} step={0.01} />
            <ToggleField label={tr("muon_nesterov")} value={config.muon_nesterov} onChange={(v) => set('muon_nesterov', v)} />
          </div>
        )}
        {config.optimizer === 'lion' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("lion_beta1")} type="float" value={config.lion_beta1} onChange={(v) => set('lion_beta1', v as number)} step={0.01} />
            <InputField label={tr("lion_beta2")} type="float" value={config.lion_beta2} onChange={(v) => set('lion_beta2', v as number)} step={0.01} />
          </div>
        )}
        {config.optimizer === 'sophia' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("sophia_beta1")} type="float" value={config.sophia_beta1} onChange={(v) => set('sophia_beta1', v as number)} step={0.001} />
            <InputField label={tr("sophia_beta2")} type="float" value={config.sophia_beta2} onChange={(v) => set('sophia_beta2', v as number)} step={0.001} />
            <InputField label={tr("sophia_rho")} type="float" value={config.sophia_rho} onChange={(v) => set('sophia_rho', v as number)} step={0.001} />
          </div>
        )}
      </FormSection>

      {/* Scheduler — RLHF runs at constant LR (backend has no scheduler) */}
      {!isRLHF && (
      <FormSection title={tr("Scheduler")} learn={SECTION_LEARN.scheduler}>
        <SelectField
          label={tr("scheduler")}
          value={config.scheduler}
          onChange={(v) => set('scheduler', v as TrainingConfig['scheduler'])}
          options={[
            { value: 'cosine', label: tr('Cosine Annealing') },
            ...(!isSFT ? [{ value: 'wsd', label: tr('WSD — Warmup / Stable / Decay') }] : []),
            { value: 'linear', label: tr('Linear Decay') },
            { value: 'polynomial', label: tr('Polynomial') },
            { value: 'constant', label: tr('Constant') },
            { value: 'adaptive', label: tr('Adaptive') },
          ]}
          hint={tr("WSD combines warmup, a constant plateau and a final decay.")}
        />
        {config.scheduler === 'wsd' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("decay_fraction")} type="float" value={config.wsd_decay_fraction} onChange={(v) => set('wsd_decay_fraction', v as number)} step={0.05} hint={tr("Fraction of the step budget used for the final decay")} />
          </div>
        )}
        {config.scheduler === 'adaptive' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("adaptive_window")} type="number" value={config.adaptive_window} onChange={(v) => set('adaptive_window', v as number)} />
            <InputField label={tr("adaptive_patience")} type="number" value={config.adaptive_patience} onChange={(v) => set('adaptive_patience', v as number)} />
            <InputField label={tr("increase_factor")} type="float" value={config.adaptive_increase_factor} onChange={(v) => set('adaptive_increase_factor', v as number)} step={0.01} />
            <InputField label={tr("decrease_factor")} type="float" value={config.adaptive_decrease_factor} onChange={(v) => set('adaptive_decrease_factor', v as number)} step={0.01} />
            <InputField label={tr("min_lr")} type="float" value={config.adaptive_min_lr} onChange={(v) => set('adaptive_min_lr', v as number)} step={1e-7} />
            <InputField label={tr("threshold")} type="float" value={config.adaptive_threshold} onChange={(v) => set('adaptive_threshold', v as number)} step={0.001} />
          </div>
        )}
      </FormSection>
      )}

      {/* Loss — RLHF's loss is defined by the algorithm above */}
      {!isRLHF && (
      <FormSection title={tr("Loss Function")} learn={SECTION_LEARN.loss}>
        <SelectField
          label={tr("loss_fn")}
          value={config.loss_fn}
          onChange={(v) => set('loss_fn', v as TrainingConfig['loss_fn'])}
          options={[
            { value: 'cross_entropy', label: tr('Cross Entropy') },
            { value: 'maxis', label: 'MAXIS' },
          ]}
        />
        {config.loss_fn === 'cross_entropy' && !isSFT && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("z_loss_weight")} type="float" value={config.z_loss_weight} onChange={(v) => set('z_loss_weight', v as number)} step={1e-5} hint={tr("Penalty on logit magnitude. Zero disables it.")} />
          </div>
        )}
        {config.loss_fn === 'maxis' && (
          <div className="ml-4 pl-3 border-l-2 border-slate-700 space-y-3">
            <InputField label={tr("n_candidates")} type="number" value={config.maxis_n_candidates} onChange={(v) => set('maxis_n_candidates', v as number)} />
            <InputField label={tr("low_rank_dim")} type="number" value={config.maxis_low_rank_dim} onChange={(v) => set('maxis_low_rank_dim', v as number)} />
            <InputField label={tr("chunk_size")} type="number" value={config.maxis_chunk_size} onChange={(v) => set('maxis_chunk_size', v as number)} />
            <InputField label={tr("aux_weight")} type="float" value={config.maxis_aux_weight} onChange={(v) => set('maxis_aux_weight', v as number)} step={0.01} />
          </div>
        )}
      </FormSection>
      )}

      {/* Training loop */}
      <FormSection title={tr("Training Loop")} learn={SECTION_LEARN.loop}>
        <InputField label={tr("batch_size")} type="number" value={config.batch_size} onChange={(v) => set('batch_size', v as number)} min={1} hint={isRLHF ? tr('Prompts per rollout batch') : tr('Sequences per forward pass. Raise within the available VRAM, then use grad accumulation')} />
        {isRLHF && (
          <InputField label={tr("mini_batch_size")} type="number" value={rlhf.mini_batch_size ?? 4} onChange={(v) => setRLHF('mini_batch_size', v as number)} min={1} hint={tr("Optimization slice of the rollout batch — must divide batch_size")} />
        )}
        <InputField label={tr("grad_accum_steps")} type="number" value={config.gradient_accumulation_steps} onChange={(v) => set('gradient_accumulation_steps', v as number)} hint={tr("Effective batch = batch_size × accum_steps")} />
        <InputField label={tr("max_steps")} type="number" value={config.max_steps} onChange={(v) => set('max_steps', v as number)} hint={isRLHF ? tr('Maximum RLHF steps. Choose the budget by following evaluation results.') : isSFT ? tr('Total training batches. Tokens seen ≈ max_steps × batch_size × seq_len') : tr('Total weight updates. Tokens seen ≈ max_steps × batch_size × gradient_accumulation_steps × (seq_len − 1)')} />
        {!isRLHF && (
          <InputField label={tr("warmup_steps")} type="number" value={config.warmup_steps} onChange={(v) => set('warmup_steps', v as number)} hint={tr("Steps to ramp LR from 0 — protects early training. ~1-10% of max_steps")} />
        )}
        <InputField label={tr("eval_every")} type="number" value={config.eval_every} onChange={(v) => set('eval_every', v as number)} />
        {!isRLHF && (
          <InputField label={tr("eval_steps")} type="number" value={config.eval_steps} onChange={(v) => set('eval_steps', v as number)} />
        )}
        {isSFT && (
          <>
            <InputField label={tr("log_every")} type="number" value={sft.log_every ?? 10} onChange={(v) => setSFT('log_every', v as number)} />
            <InputField label={tr("save_every")} type="number" value={sft.save_every ?? 500} onChange={(v) => setSFT('save_every', v as number)} />
          </>
        )}
        <AdvancedSection>
          {!isRLHF && <ToggleField label={tr("save_best_only")} value={config.save_best_only ?? true} onChange={(v) => set('save_best_only', v)} />}
          {!isSFT && <ToggleField label={tr("torch.compile (experimental)")} value={config.use_compile ?? false} onChange={(v) => set('use_compile', v)} />}
          {!isSFT && <ToggleField label={tr("doc-boundary masks")} value={config.use_doc_masks ?? false} onChange={(v) => set('use_doc_masks', v)} />}
          {isSFT && (
            <>
              {!isRLHF && (
              <InputField
                label={tr("dropout_override")}
                type="float"
                value={sft.dropout_override ?? ''}
                onChange={(v) => setSFT('dropout_override', v === 0 ? undefined : v as number)}
                step={0.01}
                min={0}
                max={1}
                placeholder={tr("(use model default)")}
                hint={tr("Override model dropout during SFT")}
              />
              )}
              <div>
                <label className="text-sm text-slate-400 w-44 inline-block mb-1">{tr("lora_target_modules")}</label>
                <input
                  type="text"
                  value={(sft.lora_target_modules ?? []).join(', ')}
                  onChange={(e) => {
                    const modules = e.target.value.split(',').map((s) => s.trim()).filter(Boolean)
                    setSFT('lora_target_modules', modules.length > 0 ? modules : undefined)
                  }}
                  placeholder={tr("q_proj, v_proj (comma-separated, custom preset only)")}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-slate-100 focus:outline-hidden focus:border-accent text-sm placeholder-slate-600"
                />
                <p className="text-xs text-slate-600 mt-1">{tr("Only used when lora_preset is set to custom")}</p>
              </div>
            </>
          )}
        </AdvancedSection>
      </FormSection>
    </div>
  )
}
