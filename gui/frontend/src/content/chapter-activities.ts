import type { Localized } from './curriculum'
import { FOUNDATION_ACTIVITIES } from './chapter-activities-foundations'
import { ADVANCED_ACTIVITIES } from './chapter-activities-advanced'
import { COMPOSITION_ACTIVITIES } from './chapter-activities-composition'

export interface ChapterExploration {
  title: Localized
  change: Localized
  observe: Localized
}

/** One guided experiment and optional follow-ups, using the chapter's actual tools. */
export interface ChapterActivity {
  question: Localized
  setup: Localized
  action: Localized
  readout: Localized
  visual: { steps: Localized<string[]>; caption: Localized }
  explorations: ChapterExploration[]
}

const activities: Record<string, ChapterActivity> = {
  ...FOUNDATION_ACTIVITIES,
  ...ADVANCED_ACTIVITIES,
  ...COMPOSITION_ACTIVITIES,
}

export function chapterActivity(chapterId: string): ChapterActivity | undefined {
  return activities[chapterId]
}
