import { describe, expect, it } from 'vitest'
import { ADVANCED_CHAPTERS, ADVANCED_TUTORIALS } from '../advanced-chapters'
import { ARCHITECTURE_DOSSIERS } from '../architecture-dossiers'

describe('advanced curriculum',()=>{
 it('provides complete localized reading stages without executable defaults',()=>{expect(ADVANCED_CHAPTERS.map(c=>c.number)).toEqual(Array.from({length:24},(_,i)=>i+21));for(const c of ADVANCED_CHAPTERS){expect(c).not.toHaveProperty('graph');expect(c).not.toHaveProperty('training');for(const lines of Object.values(ADVANCED_TUTORIALS[c.id])){expect(lines.fr.length).toBeGreaterThan(0);expect(lines.fr.length).toBe(lines.en.length)}}})
 it('uses total latent width and the actual assistant-format control',()=>{expect(ADVANCED_TUTORIALS['25'].network.en.join(' ')).toContain('“Output dimension” 16');expect(ADVANCED_TUTORIALS['25'].network.en.join(' ')).toContain('“Number of heads” 4');for(const id of ['38','39','40','41','42']){expect(ADVANCED_TUTORIALS[id].try.en.join(' ')).toContain('Question for the assistant');expect(ADVANCED_TUTORIALS[id].try.fr.join(' ')).toContain('Question à l’assistant')}})
 it('defines DPO, GRPO and distillation separately and does not invent an export training objective',()=>{expect(ADVANCED_CHAPTERS.find(c=>c.number===40)!.formula![0].expression).toContain('L_DPO');expect(ADVANCED_CHAPTERS.find(c=>c.number===41)!.formula![0].expression).toContain('std(r)');expect(ADVANCED_CHAPTERS.find(c=>c.number===42)!.formula![0].expression).toContain('temperature²');expect(ADVANCED_CHAPTERS.find(c=>c.number===43)!.formula![0].expression).toContain('logits_reload')})
 it('pins primary-source model variants and states reduced exercise limits in both languages',()=>{expect(new Set(ARCHITECTURE_DOSSIERS.map(d=>d.id)).size).toBe(ARCHITECTURE_DOSSIERS.length);for(const d of ARCHITECTURE_DOSSIERS){expect(d.variant.length).toBeGreaterThan(0);expect(d.revision.length).toBeGreaterThan(0);expect(d.sources.length).toBeGreaterThan(0);expect(d.limits.fr.length).toBeGreaterThan(0);expect(d.limits.fr.length).toBe(d.limits.en.length);expect(d.sources.every(source=>new URL(source.url).protocol==='https:')).toBe(true)}const q4=ARCHITECTURE_DOSSIERS.find(d=>d.id.includes('qwen4'))!;expect(q4.scope.en).toMatch(/overview|announcement/i)})
 it('places base-model, adaptation data and parameter choices before construction and keeps QLoRA as a separate experiment',()=>{
  for(const id of ['38','39','40','41','42']){
   expect(ADVANCED_TUTORIALS[id].data.en.join(' ')).toContain('base')
   expect(ADVANCED_TUTORIALS[id].data.fr.join(' ')).toContain('base')
   expect(ADVANCED_TUTORIALS[id].data.en.join(' ')).toContain('“Adaptation dataset”')
   expect(ADVANCED_TUTORIALS[id].data.fr.join(' ')).toContain('« Jeu d’adaptation »')
   expect(ADVANCED_TUTORIALS[id].data.en.join(' ')).toContain('“Build tokenizer and inspect data”')
  }
  expect(ADVANCED_TUTORIALS['39'].data.fr.join(' ')).toContain('« Projections à adapter »')
  expect(ADVANCED_TUTORIALS['39'].data.fr.join(' ')).toContain('« Rang LoRA » 4')
  expect(ADVANCED_TUTORIALS['41'].data.en.join(' ')).toContain('“Responses per group” 4')
  expect(ADVANCED_TUTORIALS['41'].data.en.join(' ')).toContain('“GRPO response budget” 4')
  expect(ADVANCED_CHAPTERS.find(c=>c.id==='39')!.experiments.en.join(' ')).toContain('For QLoRA')
 })
 it('keeps balancing as the guided change and isolates the optional shared branch',()=>{
  expect(ADVANCED_TUTORIALS['21'].network.fr.join(' ')).toContain('« Nombre retenu (top-k) »')
  expect(ADVANCED_TUTORIALS['21'].network.en.join(' ')).toContain('“Balance coefficient”')
  const second=ADVANCED_CHAPTERS.find(c=>c.id==='22')!
  expect(second.instructions.en.join(' ')).toMatch(/(?:z|Z)-loss coefficient.*0/)
  expect(second.instructions.en.join(' ')).toMatch(/balance coefficient 0.*0\.01/)
  expect(second.instructions.en.join(' ')).not.toMatch(/add a shared branch/i)
  expect(second.experiments.en.join(' ')).toMatch(/Optional:.*0\.01.*0\.1/)
  expect(second.experiments.en.join(' ')).toMatch(/return to coefficient 0\.01.*add a shared branch.*baseline without this branch/)
  expect(second.experiments.fr.join(' ')).toMatch(/revenir au coefficient 0,01.*branche partagée.*référence sans cette branche/)
 })
 it('gives a finite GRPO advantage computation for equal rewards',()=>{
  const formula=ADVANCED_CHAPTERS.find(c=>c.number===41)!.formula![0]
  expect(formula.expression).toContain('max(std(r), epsilon)')
  expect(formula.code).toContain('std(unbiased=False).clamp_min(1e-8)')
  expect(formula.explanation.en).toContain('zero advantages')
 })
})
