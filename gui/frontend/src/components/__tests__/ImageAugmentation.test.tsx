import { fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import ImageAugmentation from '../ImageAugmentation'
import { RECOMMENDED_IMAGE_AUGMENTATION } from '../../utils/image-augmentation'

describe('training image variation controls',()=>{
  it('adds settings only after an explicit selection and removes them when disabled',()=>{
    const change=vi.fn()
    function Study(){const [value,setValue]=useState<Record<string,number|string>>();return <ImageAugmentation value={value} onChange={next=>{change(next);setValue(next)}} locale="fr" supported/>}
    render(<Study/>)
    const enabled=screen.getByRole('checkbox',{name:'Varier les images pendant l’entraînement'}) as HTMLInputElement
    expect(enabled.checked).toBe(false)
    expect(screen.queryByLabelText('Déplacement maximal (pixels)')).toBeNull()
    expect(change).not.toHaveBeenCalled()
    fireEvent.click(enabled)
    expect(change).toHaveBeenLastCalledWith(RECOMMENDED_IMAGE_AUGMENTATION)
    fireEvent.change(screen.getByLabelText('Échelle minimale'),{target:{value:'.8'}})
    expect(change).toHaveBeenLastCalledWith({...RECOMMENDED_IMAGE_AUGMENTATION,scale_min:.8})
    fireEvent.change(screen.getByLabelText('Échelle maximale'),{target:{value:''}})
    expect(change).toHaveBeenLastCalledWith({...RECOMMENDED_IMAGE_AUGMENTATION,scale_min:.8,scale_max:''})
    fireEvent.click(enabled)
    expect(change).toHaveBeenLastCalledWith(undefined)
  })

  it('allows disabling unsupported saved settings without silently changing them',()=>{
    const change=vi.fn()
    render(<ImageAugmentation value={RECOMMENDED_IMAGE_AUGMENTATION} onChange={change} locale="en" supported={false} error="Unsupported dataset"/>)
    expect(screen.getByRole('group',{name:'Training image variations'}).getAttribute('aria-invalid')).toBe('true')
    expect(change).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('checkbox',{name:'Vary images during training'}))
    expect(change).toHaveBeenCalledWith(undefined)
  })
})
