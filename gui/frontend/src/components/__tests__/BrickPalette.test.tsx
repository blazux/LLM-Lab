import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import BrickPalette from '../BrickPalette'
import { getBrickPreset } from '../../content/workshop-bricks'

beforeEach(() => { vi.stubGlobal('fetch', vi.fn(() => { throw new Error('The brick palette must not contact the server.') })) })

describe('Categorized architecture bricks', () => {
  it('shows familiar attention and FFN variants while keeping advanced sections folded', () => {
    render(<BrickPalette onAdd={vi.fn()} nested={false} canRepeat />)
    expect(screen.getByRole('navigation', { name: 'Layer palette' })).toBeTruthy()
    for (const name of ['MHA Attention', 'GQA Attention', 'MQA Attention', 'MLA Attention', 'SwiGLU FFN', 'GeGLU FFN']) {
      expect(screen.getByRole('button', { name: new RegExp(`${name}$`) })).toBeTruthy()
    }
    expect(screen.getByRole('button', { name: /Sparse & hybrid attention/ }).getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByRole('button', { name: /QSA Sparse Attention/ })).toBeNull()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('adds only the selected executable preset and preserves the default FFN accessible name', () => {
    const onAdd = vi.fn()
    render(<BrickPalette onAdd={onAdd} nested={false} canRepeat />)
    fireEvent.click(screen.getByRole('button', { name: /＋ Feed-Forward Network/ }))
    expect(onAdd).toHaveBeenCalledWith(getBrickPreset('ffn-swiglu'))
    fireEvent.click(screen.getByRole('button', { name: /＋ MQA Attention/ }))
    expect(onAdd).toHaveBeenLastCalledWith(getBrickPreset('attention-mqa'))
    expect(fetch).not.toHaveBeenCalled()
  })

  it('searches folded advanced bricks and sends a stable preset ID when dragging', () => {
    render(<BrickPalette onAdd={vi.fn()} nested={false} canRepeat />)
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search layers and blocks' }), { target: { value: 'qsa' } })
    const match = screen.getByRole('button', { name: /＋ QSA Sparse Attention/ })
    expect(screen.getByRole('status').textContent).toBe('1 matching brick')
    expect(screen.getByRole('button', { name: /Sparse & hybrid attention/ }).getAttribute('aria-expanded')).toBe('true')
    const dataTransfer = { setData: vi.fn(), effectAllowed: '' }
    fireEvent.dragStart(match, { dataTransfer })
    expect(dataTransfer.setData).toHaveBeenCalledWith('application/llmlab-preset', 'attention-qsa')
    expect(dataTransfer.effectAllowed).toBe('copy')
    fireEvent.click(screen.getByRole('button', { name: 'Clear brick search' }))
    expect(screen.getByRole('button', { name: /＋ GQA Attention/ })).toBeTruthy()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('offers auxiliary boundary ports only inside a block and omits the root embedding there', () => {
    const view = render(<BrickPalette onAdd={vi.fn()} nested={false} canRepeat />)
    expect(screen.queryByRole('region', { name: 'Block interfaces' })).toBeNull()
    view.rerender(<BrickPalette onAdd={vi.fn()} nested canRepeat />)
    expect(screen.queryByRole('button', { name: /＋ Token Embedding/ })).toBeNull()
    const boundaries = screen.getByRole('region', { name: 'Block interfaces' })
    fireEvent.click(within(boundaries).getByRole('button', { name: /Block interfaces/ }))
    expect(within(boundaries).getByRole('button', { name: /＋ Shared KV Input/ })).toBeTruthy()
    expect(within(boundaries).getByRole('button', { name: /＋ Per-Layer Inputs/ })).toBeTruthy()
    expect(within(boundaries).getByRole('button', { name: /＋ KV Output/ })).toBeTruthy()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('keeps repeated blocks unavailable until their template is ready', () => {
    const onAdd = vi.fn()
    const view = render(<BrickPalette onAdd={onAdd} nested={false} canRepeat={false} />)
    const repeat = screen.getByRole('button', { name: /＋ Decoder Block/ }) as HTMLButtonElement
    expect(repeat.disabled).toBe(true)
    expect(repeat.draggable).toBe(false)
    fireEvent.click(repeat)
    expect(onAdd).not.toHaveBeenCalled()
    view.rerender(<BrickPalette onAdd={onAdd} nested={false} canRepeat />)
    fireEvent.click(screen.getByRole('button', { name: /＋ Decoder Block/ }))
    expect(onAdd).toHaveBeenCalledWith(getBrickPreset('decoder-block'))
  })

  it('keeps additive positions distinct from attention position methods', () => {
    const onAdd = vi.fn()
    render(<BrickPalette onAdd={onAdd} nested={false} canRepeat />)
    expect(screen.getByText(/RoPE and ALiBi act inside attention/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /＋ Positional Encoding/ }))
    expect(onAdd).toHaveBeenCalledWith(getBrickPreset('position-sinusoidal'))
    fireEvent.click(screen.getByRole('button', { name: /＋ GQA \+ ALiBi/ }))
    expect(onAdd).toHaveBeenLastCalledWith(getBrickPreset('attention-alibi'))
    expect(onAdd.mock.calls[1][0]).toMatchObject({ kind: 'attention', params: { position: 'alibi' } })
  })

  it('reports an empty search and restores the categories when cleared', () => {
    render(<BrickPalette onAdd={vi.fn()} nested={false} canRepeat />)
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'unavailablebrick' } })
    expect(screen.getByText(/No matching bricks/)).toBeTruthy()
    expect(screen.getByRole('status').textContent).toBe('0 matching bricks')
    fireEvent.click(screen.getByRole('button', { name: 'Clear brick search' }))
    expect(screen.getByRole('button', { name: /＋ Token Embedding/ })).toBeTruthy()
    expect(screen.queryByText(/No matching bricks/)).toBeNull()
  })

  it('finds rotary methods on the attention bricks without presenting a standalone RoPE layer', () => {
    render(<BrickPalette onAdd={vi.fn()} nested={false} canRepeat />)
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'RoPE' } })
    expect(screen.getByRole('button', { name: /＋ GQA Attention/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /＋ MHA Attention/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /^＋ RoPE$/ })).toBeNull()
  })
})
