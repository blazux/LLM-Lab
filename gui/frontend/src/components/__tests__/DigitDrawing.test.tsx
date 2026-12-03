import { useState } from 'react'
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import DigitDrawing from '../DigitDrawing'

function DrawingStudy() {
  const [pixels, setPixels] = useState(Array(64).fill(0))
  return <><DigitDrawing pixels={pixels} onChange={setPixels} label="Trial digit" locale="en"/><output aria-label="Pixels">{JSON.stringify(pixels)}</output></>
}
const pixels = ():number[] => JSON.parse(screen.getByLabelText('Pixels').textContent!)
function pointer(target:HTMLElement,type:string,x:number,y:number) {
  const event=new MouseEvent(type,{bubbles:true,button:0,clientX:x,clientY:y})
  Object.defineProperty(event,'pointerId',{value:3})
  fireEvent(target,event)
}

describe('DigitDrawing',()=>{
  it('can correct a pixel, clear a whole digit and immediately draw a second digit',()=>{
    render(<DrawingStudy/>)
    fireEvent.click(screen.getByLabelText('Trial digit 10'))
    expect(pixels()[9]).toBe(16)
    fireEvent.click(screen.getByLabelText('Eraser · Trial digit'))
    fireEvent.click(screen.getByLabelText('Trial digit 10'))
    expect(pixels().every(value=>value===0)).toBe(true)
    fireEvent.click(screen.getByLabelText('Pencil · Trial digit'))
    fireEvent.click(screen.getByLabelText('Trial digit 20'))
    fireEvent.click(screen.getByLabelText('Clear drawing · Trial digit'))
    expect(pixels().every(value=>value===0)).toBe(true)
    fireEvent.click(screen.getByLabelText('Trial digit 50'))
    expect(pixels().filter(value=>value===16)).toHaveLength(1)
    expect(pixels()[49]).toBe(16)
  })

  it('draws a continuous captured-pointer stroke and stops when the gesture is cancelled',()=>{
    render(<DrawingStudy/>)
    const grid=screen.getByRole('group',{name:'Trial digit'})
    vi.spyOn(grid,'getBoundingClientRect').mockReturnValue({x:0,y:0,left:0,top:0,right:256,bottom:256,width:256,height:256,toJSON:()=>({})})
    pointer(screen.getByLabelText('Trial digit 1'),'pointerdown',16,16)
    pointer(grid,'pointermove',144,16)
    expect(pixels().slice(0,5)).toEqual([16,16,16,16,16])
    pointer(grid,'pointercancel',144,16)
    pointer(grid,'pointermove',240,16)
    expect(pixels().slice(5,8)).toEqual([0,0,0])
  })
})
