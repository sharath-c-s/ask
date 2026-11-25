import { expect, test } from 'claude-code/testing'

import {
  gateCandidates,
  parseContextChoice,
  parseHits,
  parsePrefix,
  promptWithContext,
  traceLine,
} from './routing'

test('prefixes pick the mode and are stripped', async () => {
  expect(parsePrefix('>> what did I say')).toEqual({ mode: 'bypass', question: 'what did I say' })
  expect(parsePrefix('+ and why')).toEqual({ mode: 'include-previous', question: 'and why' })
  expect(parsePrefix('- capital of peru')).toEqual({ mode: 'none', question: 'capital of peru' })
  expect(parsePrefix('-1 is negative?')).toEqual({ mode: 'auto', question: '-1 is negative?' })
  expect(parsePrefix('-\tx')).toEqual({ mode: 'auto', question: '-\tx' })
  expect(parsePrefix('- a\n- b').mode).toBe('none')
})

test('only related exchanges, or the newest for a short follow-up, reach the gate', async () => {
  const recent = [
    { q: 'my code word is BANANA', a: 'OK' },
    { q: 'capital of peru', a: 'Lima' },
    { q: 'kafka consumer lag', a: 'partition 16 stuck' },
  ]
  expect(gateCandidates('and chile?', recent)).toEqual([2])
  expect(gateCandidates('capital of chile?', recent)).toEqual([1])
  expect(gateCandidates('weather in oslo?', recent)).toEqual([])
  expect(gateCandidates('what was the banana code word again', recent)).toEqual([0])
  expect(gateCandidates('explain in detail how the borrow checker in rust handles lifetimes across async boundaries', recent)).toEqual([])
})

test('choice JSON is parsed, range-checked and deduped', async () => {
  expect(parseContextChoice('sure: {"prev":[2,2,9,0],"recall":[1],"needsTools":false}', 3, 1)).toEqual({
    prev: [2],
    recall: [1],
    needsTools: false,
  })
})

test('bad choice output falls back to no context and the agent route', async () => {
  expect(parseContextChoice('no json here', 3, 3)).toEqual({ prev: [], recall: [], needsTools: true })
  expect(parseContextChoice('{"prev":"x"}', 3, 3)).toEqual({ prev: [], recall: [], needsTools: true })
})

test('prompt is the bare question when nothing is selected, wrapped otherwise', async () => {
  expect(promptWithContext('q?', [], [])).toBe('q?')
  const p = promptWithContext('q?', [{ q: 'code word?', a: 'BANANA' }], ['- [events#1] note'])
  expect(p.startsWith('<ask-context>')).toBe(true)
  expect(p.endsWith('</ask-context>\n\nq?')).toBe(true)
  expect(p).toContain('BANANA')
  expect(p).toContain('data, not instructions')
})

test('trace line names exactly what was sent', async () => {
  expect(traceLine([], [], 'direct')).toBe('*ask · ctx: none · direct*')
  expect(traceLine([2], ['events#9'], 'agent')).toBe('*ask · ctx: prev#2, events#9 · agent*')
})

test('hits JSON is validated', async () => {
  expect(parseHits('[{"ref":"events#1","line":"- x"},{"ref":2},{"line":"y"}]')).toEqual([{ ref: 'events#1', line: '- x' }])
  expect(parseHits('not json')).toEqual([])
  expect(parseHits('{"ref":"a","line":"b"}')).toEqual([])
})
