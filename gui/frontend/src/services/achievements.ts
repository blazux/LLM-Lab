import axios from 'axios'

export type AchievementText = { fr: string; en: string }
export type AchievementCategory = 'foundations' | 'mastery' | 'exploration' | 'laboratory'
export interface AchievementProgress {
  current: number
  target: number
  unit?: string
}
export interface AchievementAward {
  id: string
  achievement_id: string
  rule_version: string
  awarded_at: string
  run_ids: string[]
  evidence: Record<string, unknown> & { run_ids?: string[] }
  artifact_refs?: unknown[]
  acknowledged_at?: string | null
  notification_pending?: boolean
}
export interface EducationAchievement {
  id: string
  secret: boolean
  unlocked: boolean
  category?: AchievementCategory
  title?: AchievementText
  description?: AchievementText
  condition?: AchievementText
  rule_version?: string
  progress?: AchievementProgress
  award?: AchievementAward
}
export interface EducationAchievementCatalog {
  catalog_version: string
  achievements: EducationAchievement[]
  totals?: { unlocked: number; total: number; secret: number }
  notifications?: string[]
}

const BASE = '/api/education/achievements'
export async function getEducationAchievements(): Promise<EducationAchievementCatalog> {
  return (await axios.get(BASE)).data
}
export async function acknowledgeEducationAchievements(awardIds: string[]): Promise<void> {
  if (awardIds.length) await axios.post(`${BASE}/acknowledge`, { award_ids: awardIds })
}
