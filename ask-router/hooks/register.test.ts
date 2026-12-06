import { expect, mock, test } from 'claude-code/testing'

// Hooks registered here sit beneath the mod and stand for the engine.
type Calls = {
  engineSteps: number
  gate: string[]
  answer: string[]
  argv: string[][]
  submitted: string[]
  agentInput: string[]
  written: Record<string, string>
  newestUser?: string
}
type Opts = { gate?: string; failGate?: boolean; agentExit?: number }

function engine(on: any, calls: Calls, opts: Opts = {}) {
  on('prompt.submit', (_: unknown, e: { text: string }) => {
    calls.submitted.push(e.text)
    return { text: e.text }
  })
  on('command.run', () => ({ text: '' }))
  on('ui.status', () => ({ value: undefined }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('session.id', () => ({ value: 'live-session' }))
  on('process.hookEnv', () => ({ value: { CLAUDE_PLUGIN_ROOT: '/plugin', CLAUDE_PLUGIN_DATA: '/data' } }))
  on('ui.open', () => ({ value: { isPlaced: true } }))
  on('fs.write', (_: unknown, e: { path: string; data: { base64: string } }) => {
    calls.written[e.path] = e.data.base64
    return { value: undefined }
  })
  // claude -p in stream-json mode: one tool call, its result, then the final result event.
  on('process.spawn', async function* (_: unknown, e: { argv: string[]; input?: string }) {
    calls.argv.push([...e.argv])
    calls.agentInput.push(e.input ?? '')
    const exit = opts.agentExit ?? 0
    const ev = (x: unknown) => JSON.stringify(x) + '\n'
    yield { stream: 'stdout', text: ev({ type: 'system', subtype: 'init', model: 'sonnet', tools: ['Read'] }) }
    yield { stream: 'stdout', text: ev({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'Read', input: { file_path: 'README.md' } }] } }).slice(0, 20) }
    yield { stream: 'stdout', text: ev({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'Read', input: { file_path: 'README.md' } }] } }).slice(20) }
    if (exit) {
      yield { stream: 'stderr', text: 'boom\n' }
      return { value: { code: exit, signal: null } }
    }
    yield { stream: 'stdout', text: ev({ type: 'result', result: 'AGENT ANSWER', is_error: false, num_turns: 2, total_cost_usd: 0.01, duration_ms: 3000 }) }
    // A test's stand-in for a call on $ returns { value }, a stream's end included.
    return { value: { code: 0, signal: null } }
  })
  on('session.cwd', () => ({ value: '/' }))
  on('session.messages', () => ({ value: calls.newestUser === undefined ? [] : [{ role: 'user', text: calls.newestUser, toolUses: [] }] }))
  on('process.run', (_: unknown, e: { argv: string[] }) => {
    calls.argv.push([...e.argv])
    if (e.argv.includes('--hits-json')) return { value: { exitCode: 0, stdout: '[]', stderr: '' } }
    const exit = opts.agentExit ?? 0
    return { value: { exitCode: exit, stdout: exit ? '' : 'AGENT ANSWER', stderr: exit ? 'boom' : '' } }
  })
  on('model.complete', (_: unknown, e: { prompt: string; model: string }) => {
    if (e.model === 'haiku') {
      calls.gate.push(e.prompt)
      if (opts.failGate) throw new Error('gate down')
      return { value: { isAnswered: true, text: opts.gate ?? '{"prev":[],"recall":[],"needsTools":false}', usage: {} } }
    }
    if (e.model !== 'sonnet') throw new Error(`answer model ${e.model}, want sonnet`)
    calls.answer.push(e.prompt)
    return { value: { isAnswered: true, text: 'DIRECT ANSWER', usage: {} } }
  })
  on('turn.step', async function* (_: unknown, e: { turnId: string; index: number }) {
    calls.engineSteps++
    yield { kind: 'text', index: 0, text: 'ENGINE' }
    return { turnId: e.turnId, index: e.index, answer: 'ENGINE', toolUses: [], stopReason: 'end_turn', usage: null }
  })
}

const STEP = { turnId: 't1', index: 0, model: 'opus', messageCount: 3 }
const USER = { kind: 'composer' } as const

async function step($: any): Promise<string> {
  let out = ''
  for await (const c of $.turn.step(STEP)) if (c.kind === 'text') out += c.text
  return out
}

async function turn($: any, text: string, extra: Record<string, unknown> = {}): Promise<string> {
  await $.prompt.submit({ text, wait: false, origin: USER, ...extra })
  return step($)
}

async function setup($: any, on: any, opts: Opts = {}, askOn = true): Promise<Calls> {
  const calls: Calls = { engineSteps: 0, gate: [], answer: [], argv: [], submitted: [], agentInput: [], written: {} }
  engine(on, calls, opts)
  if (askOn) await $.command.run({ command: 'ask', args: 'on', origin: USER, presentation: { isFullscreen: false, columns: 80 } })
  return calls
}

test('ask mode off: every turn goes to the engine', async ($, on) => {
  const calls = await setup($, on, {}, false)
  expect(await turn($, 'hello')).toContain('ENGINE')
  expect(calls.engineSteps).toBe(1)
})

test('ask mode on: the engine never sees the turn, and "- " sends no earlier exchange', async ($, on) => {
  const calls = await setup($, on)
  expect(await turn($, 'my code word is BANANA')).toContain('DIRECT ANSWER')
  const out = await turn($, '- list every code word I told you')
  expect(out).toContain('ctx: none')
  expect(calls.engineSteps).toBe(0)
  expect([...calls.gate.slice(1), ...calls.answer.slice(1)].some(p => p.includes('BANANA'))).toBe(false)
})

test('"+ " puts the previous exchange in the answer prompt', async ($, on) => {
  const calls = await setup($, on)
  await turn($, 'my code word is BANANA')
  expect(await turn($, '+ which code word?')).toContain('prev#1')
  expect(calls.answer[1]).toContain('BANANA')
})

test('an unrelated question shows the gate no earlier exchange', async ($, on) => {
  const calls = await setup($, on)
  await turn($, 'my code word is BANANA')
  await turn($, 'weather in oslo?')
  expect(calls.gate[1]).toContain('EARLIER EXCHANGES IN THIS SESSION:\n(none)')
})

test('">> " is the one way to a normal full-history turn, attachments included', async ($, on) => {
  const calls = await setup($, on)
  expect(await turn($, '>> summarize this session')).toContain('ENGINE')
  const r = await $.prompt.submit({ text: '>> what is in this image', wait: false, origin: USER, attachments: [{ type: 'image' }] })
  expect(r.drop).toBeUndefined()
  expect(calls.engineSteps).toBe(1)
})

test('an attachment ask mode cannot read is refused, never passed on bare', async ($, on) => {
  // The test host answers no $.prompt.media (the engine's own read), so this exercises the failure path;
  // the saved-file path is checked live.
  const calls = await setup($, on)
  const r = await $.prompt.submit({ text: 'what is this', wait: false, origin: USER, attachments: [{ type: 'image', id: 'x' }] })
  expect(r.drop).toContain('could not read an attachment')
  expect(calls.submitted.length).toBe(0)
})

test('a turn with no bound question answers with an error, never the engine or a guess', async ($, on) => {
  const calls = await setup($, on)
  expect(await step($)).toContain('no question bound')
  expect(calls.engineSteps).toBe(0)
  expect(calls.gate.length + calls.answer.length).toBe(0)
})

test('model-running commands and non-user messages are refused, never sent', async ($, on) => {
  const calls = await setup($, on)
  await $.prompt.submit({ text: '/review', wait: false, origin: USER, command: { name: 'review', args: '' } })
  expect(await step($)).toContain('/review needs the full session')
  const held = await $.prompt.submit({ text: 'peer says: secret', wait: false, origin: { kind: 'peer' } })
  expect(held.drop).toContain('held a peer message')
  expect(calls.submitted).not.toContain('peer says: secret')
  expect(calls.engineSteps).toBe(0)
  expect(calls.gate.length + calls.answer.length).toBe(0)
})

test('a background task notification gets a normal full-history turn', async ($, on) => {
  const calls = await setup($, on)
  const r = await $.prompt.submit({ text: '<task-notification>build done</task-notification>', wait: false, origin: { kind: 'task-notification' } })
  expect(r.drop).toBeUndefined()
  expect(await step($)).toContain('ENGINE')
  expect(calls.engineSteps).toBe(1)
  expect(calls.gate.length + calls.answer.length).toBe(0)
})

test('a prompt typed mid-turn is re-queued with its prefix intact', async ($, on) => {
  const clock = mock.clock(on)
  const calls = await setup($, on)
  const r = await $.prompt.submit({ text: '- capital of peru', wait: false, origin: USER, turnId: 'running' })
  expect(r.drop).toContain('queued')
  expect(calls.submitted).not.toContain('- capital of peru')
  await clock.advance(5)
  expect(calls.submitted).toContain('- capital of peru')
  calls.newestUser = '- capital of peru'
  expect(await step($)).toContain('ctx: none')
  expect(calls.engineSteps).toBe(0)
})

test('a failing gate answers with an error, never the engine', async ($, on) => {
  const calls = await setup($, on, { failGate: true })
  expect(await turn($, 'anything')).toContain('ask-router failed')
  expect(calls.engineSteps).toBe(0)
})

test('the tools route runs a separate claude process; a failed run is not kept as an exchange', async ($, on) => {
  const calls = await setup($, on, { gate: '{"prev":[],"recall":[],"needsTools":true}', agentExit: 1 })
  expect(await turn($, 'read the README')).toContain('agent run failed (exit 1): boom')
  expect(calls.argv.find(a => a[0] === 'claude')?.includes('-p')).toBe(true)
  const recall = calls.argv.find(a => a.includes('--hits-json'))
  expect(recall?.[1]).toBe('/plugin/scripts/ask.py')
  expect(recall?.slice(-4)).toEqual(['--exclude-session', 'live-session', '--', 'read the README'])
  const status = await $.command.run({ command: 'ask', args: 'status', origin: USER, presentation: { isFullscreen: false, columns: 80 } })
  expect(status.text).toContain('0 exchanges kept')
})

test('a mid-turn ">> " prompt with attachments is refused, not queued without them', async ($, on) => {
  const calls = await setup($, on)
  const r = await $.prompt.submit({ text: '>> what is this', wait: false, origin: USER, turnId: 'running', attachments: [{ type: 'image' }] })
  expect(r.drop).toContain('cannot queue ">> " attachments')
  expect(calls.submitted.length).toBe(0)
})

test('the log pane shows the claude -p run as it streams', async ($, on) => {
  mock.clock(on)
  await setup($, on, { gate: '{"prev":[],"recall":[],"needsTools":true}' })
  await turn($, 'read the README')
  const ui = await $.ui.mount({
    plugin: 'ask-router',
    component: 'Pane',
    requestId: 'ask-log',
    surface: 'terminal',
    props: { title: 'ask · claude -p', isFocused: false, bodyColumns: 80, placement: 'dock', scroll: { offset: 0, bodyRows: 20 }, view: {} },
  })
  expect((await ui.find({ type: 'Text', text: /── read the README/ }))?.text).toBe('── read the README')
  expect((await ui.find({ type: 'Text', text: /Read README/ }))?.text).toBe('▸ Read README.md')
  expect((await ui.find({ type: 'Text', text: /^done/ }))?.text).toBe('done · 2 turns · $0.010 · 3s')
  await ui.unmount()
})

test('a throw outside the answer path fails closed through the catch handler', async ($, on) => {
  const calls = await setup($, on)
  // A queued entry makes turn.step read the clock, which nothing beneath answers here: a throw before its try.
  await $.prompt.submit({ text: 'queued one', wait: false, origin: USER, turnId: 'running' })
  expect(await step($)).toContain('nothing was sent with session history')
  expect(calls.engineSteps).toBe(0)
  expect(calls.gate.length + calls.answer.length).toBe(0)
})

test('a pending queued ">> " prompt never authorizes an unrelated turn', async ($, on) => {
  const clock = mock.clock(on)
  const calls = await setup($, on)
  await $.prompt.submit({ text: '>> send everything', wait: false, origin: USER, turnId: 'running' })
  await clock.advance(5)
  calls.newestUser = 'some internal turn text'
  expect(await step($)).toContain('no question bound')
  expect(calls.engineSteps).toBe(0)
  calls.newestUser = '>> send everything'
  expect(await step($)).toContain('ENGINE')
  expect(calls.engineSteps).toBe(1)
})
