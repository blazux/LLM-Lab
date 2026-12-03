import { describe, expect, it } from 'vitest'
import { DENSE_CHAPTERS, DENSE_TUTORIALS } from '../dense-chapters'

describe('Dense chapter instructions beside their actions',()=>{
  it('covers chapters 12–20 with the same five complete stages in both languages',()=>{
    expect(Object.keys(DENSE_TUTORIALS)).toEqual(Array.from({length:9},(_,index)=>String(index+12)))
    for(const chapter of DENSE_CHAPTERS){
      const tutorial=DENSE_TUTORIALS[chapter.id]
      expect(Object.keys(tutorial)).toEqual(['network','data','training','observation','try'])
      for(const stage of Object.values(tutorial)){
        expect(stage.fr.length).toBe(stage.en.length)
        expect(stage.fr.length).toBeGreaterThan(0)
        expect([...stage.fr,...stage.en].every(paragraph=>paragraph.trim().length>0)).toBe(true)
      }
      expect(chapter.instructions.fr).toEqual(Object.values(tutorial).flatMap(stage=>stage.fr))
      expect(chapter.instructions.en).toEqual(Object.values(tutorial).flatMap(stage=>stage.en))
      expect(tutorial).not.toHaveProperty('graph')
      expect(tutorial).not.toHaveProperty('preset')
    }
  })
})
