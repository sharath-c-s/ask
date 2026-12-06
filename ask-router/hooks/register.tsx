import { atom, read, update } from 'claude-code'
import type { EngineInterface, McpContentBlock, PromptSubmitAttachment, Register } from 'claude-code'

import type { Exchange, LogLine } from '../types'
import {
  MAX_EXCHANGES,
  gateCandidates,
  parseContextChoice,
  parseHits,
  parsePrefix,
  promptWithContext,
  routingPrompt,
  streamEvent,
  traceLine,
} from './routing'
import type { PrefixMode, RecalledNote } from './routing'

const enabled = atom({ plugin: 'ask-router', key: 'enabled' } as const, false)
// Bump the tag when Exchange's fields change: older stored values then read as [].
const exchanges = atom({ plugin: 'ask-router', key: 'exchanges' } as const, [], { shape: 'exchanges-2' })
const log = atom({ plugin: 'ask-router', key: 'log' } as const, [] as LogLine[], { shape: 'log-1' })
const LOG_PANE = 'ask-log'
const LOG_TITLE = 'ask · claude -p'
const LOG_MAX = 400

const GATE_MODEL = 'haiku'
// Single-question work: never the session's (often Opus) model. The gate is a label, so the cheapest model.
const ANSWER_MODEL = 'sonnet'
const AGENT_TIMEOUT_MS = 600_000

/** What the next main turn of a session is for, as its prompt.submit saw it. */
type Job =
  | { kind: 'question'; question: string; mode: PrefixMode; files?: string[] }
  | { kind: 'refuse'; why: string }

// Keyed by session id: one module copy can serve several sessions. Lost on reload, which fails closed (see turn.step).
const jobs = new Map<string, Job>()
// Prompts this mod re-queued, per session, in submit order. Its own submit may skip its prompt.submit hooks, so
// turn.step binds the oldest live entry to a turn that arrives with no job. An entry the host refused, or one
// older than REQUEUE_TTL_MS since its submit, is discarded, never bound to an unrelated turn.
type Requeued = { text: string; files: string[]; sentAt?: number }
const requeued = new Map<string, Requeued[]>()
const REQUEUE_TTL_MS = 120_000

function dropRequeued(sid: string, entry: Requeued): void {
  const rest = (requeued.get(sid) ?? []).filter(x => x !== entry)
  if (rest.length) requeued.set(sid, rest)
  else requeued.delete(sid)
}

async function fetchRecalledNotes($: EngineInterface, question: string, sessionId: string): Promise<RecalledNote[]> {
  try {
    // ask.py ships inside this plugin; with no total-recall database it prints [] and recall simply finds nothing.
    const root = (await $.process.hookEnv()).CLAUDE_PLUGIN_ROOT
    if (!root) return []
    const askPy = `${root}/scripts/ask.py`
    const r = await $.process.run(['python3', askPy, '--hits-json', '--exclude-session', sessionId, '--', question], {
      timeoutMs: 10_000,
    })
    if (r.exitCode !== 0) $.ui.log(`ask-router: recall failed (exit ${r.exitCode}): ${r.stderr.slice(0, 200)}`, { to: 'debug' })
    return r.exitCode === 0 ? parseHits(r.stdout) : []
  } catch (err) {
    $.ui.log(`ask-router: recall failed: ${String(err)}`, { to: 'debug' })
    return []
  }
}

/** Full note text for the tool-less route, which cannot fetch it itself; the pointer line on failure. */
async function fetchNoteText($: EngineInterface, note: RecalledNote): Promise<string> {
  const [table, id] = note.ref.split('#')
  try {
    const r = await $.mcp.call('total-recall', 'get', { table, id: Number(id) })
    const text = r.content
      .map((c: McpContentBlock) => (c.type === 'text' ? c.text ?? '' : ''))
      .filter(Boolean)
      .join('\n')
    return `[${note.ref}]\n${text}`
  } catch (err) {
    $.ui.log(`ask-router: note ${note.ref} fetch failed: ${String(err)}`, { to: 'debug' })
    return note.line
  }
}

const EXT: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/gif': 'gif',
  'image/webp': 'webp',
  'application/pdf': 'pdf',
}

/**
 * Copies a prompt's attachments to files the agent route's `claude -p` can Read. Only callable inside
 * prompt.submit: the engine answers `$.prompt.media` for the submission in flight alone.
 */
// ponytail: files accumulate under CLAUDE_PLUGIN_DATA/attachments; add an age-based sweep if the folder grows.
async function saveAttachments(
  $: EngineInterface,
  list: readonly PromptSubmitAttachment[],
): Promise<{ files: string[] } | { error: string }> {
  const data = (await $.process.hookEnv()).CLAUDE_PLUGIN_DATA
  if (!data) return { error: 'no plugin data folder' }
  const stamp = await $.clock.now()
  const files: string[] = []
  for (const [i, a] of list.entries()) {
    if (!a.id) return { error: `attachment ${i + 1} has no handle` }
    let base64 = ''
    let mediaType = a.mediaType ?? ''
    let offset: number | undefined = 0
    while (offset !== undefined) {
      const m = await $.prompt.media({ id: a.id, offset })
      if (m.deny !== undefined) return { error: m.deny }
      if (m.unreadable !== undefined) return { error: m.unreadable }
      base64 += m.base64
      mediaType = m.mediaType
      offset = m.next
    }
    const path = `${data}/attachments/${stamp}-${i + 1}.${EXT[mediaType] ?? 'bin'}`
    await $.fs.write(path, { base64 })
    files.push(path)
  }
  return { files }
}

function withFiles(question: string, files: readonly string[]): string {
  return files.length ? `${question}\n\nAttached files (read each with the Read tool):\n${files.join('\n')}` : question
}

/**
 * Runs the tools route as `claude -p` in stream-json mode, copying each event to the log pane.
 * Leaving the loop (Esc aborts the turn's signal, or the timeout) kills the child.
 */
async function runAgent(
  $: EngineInterface,
  question: string,
  prompt: string,
  files: readonly string[],
): Promise<{ answer?: string; failure?: string }> {
  const run = ((await read($, log)).at(-1)?.run ?? 0) + 1
  const add = async (lines: string[]) => {
    if (lines.length) await update($, log, l => [...l, ...lines.map(text => ({ run, text }))].slice(-LOG_MAX))
  }
  // Unasked, a pane seats only on a wide terminal; /ask log opens it at any width.
  void $.ui.open({ id: LOG_PANE, title: LOG_TITLE }).catch(() => undefined)
  await add([`── ${question.split(/\s+/).join(' ').slice(0, 200)}`])
  const dirs = [...new Set(files.map(f => f.slice(0, f.lastIndexOf('/'))))].flatMap(d => ['--add-dir', d])
  const child = $.process.spawn({
    argv: ['claude', '-p', '--model', ANSWER_MODEL, '--output-format', 'stream-json', '--verbose', ...dirs],
    cwd: await $.session.cwd(),
    input: prompt,
  })
  let timedOut = false
  const timer = $.clock.after(AGENT_TIMEOUT_MS, () => {
    timedOut = true
    void child.return(undefined as never)
  })
  let buf = ''
  let stderr = ''
  let result: { text: string; isError: boolean } | undefined
  const take = async (line: string) => {
    const ev = streamEvent(line)
    await add(ev.lines)
    if (ev.result) result = ev.result
  }
  try {
    for await (const { stream, text } of child) {
      if (stream === 'stderr') {
        stderr += text
        await add(text.split('\n').filter(l => l.trim()).map(l => `stderr: ${l.slice(0, 300)}`))
        continue
      }
      const parts = (buf + text).split('\n')
      buf = parts.pop() ?? ''
      for (const p of parts) await take(p)
    }
    if (buf.trim()) await take(buf)
  } finally {
    timer.cancel()
  }
  if (timedOut) {
    await add([`timed out after ${AGENT_TIMEOUT_MS / 1000}s`])
    return { failure: `ask-router: agent run timed out after ${AGENT_TIMEOUT_MS / 1000}s` }
  }
  const end = await child.result
  if (end.code === 0 && result && !result.isError && result.text.trim()) return { answer: result.text.trim() }
  await add([`exit ${end.code ?? end.signal}`])
  return { failure: `ask-router: agent run failed (exit ${end.code ?? end.signal}): ${(result?.text || stderr).trim().slice(-300)}` }
}

/** The newest user row of the main conversation; undefined when it cannot be read (the caller then fails closed). */
async function newestUserText($: EngineInterface): Promise<string | undefined> {
  const rows = await $.session.messages({ last: 4 })
  if (!Array.isArray(rows)) return undefined
  return [...rows].reverse().find(m => m.role === 'user' && !m.toolResults?.length)?.text
}

function result(e: { turnId: string; index: number }, answer: string) {
  return { turnId: e.turnId, index: e.index, answer, toolUses: [], stopReason: 'end_turn' as const, usage: null }
}

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    await $.command.register({
      name: 'ask',
      description: 'ask mode for this session: on | off | status | log. On: each prompt is answered fresh, with earlier turns and total-recall notes sent only when relevant. Prefixes: ">> " normal full-history turn, "+ " include previous, "- " no context. log: open the pane that streams each claude -p run.',
    })
    if (await read($, enabled)) $.ui.status('ask: on')
    return next(e)
  })

  on('command.run', { command: 'ask' }, async ($, e) => {
    const arg = e.args.trim().toLowerCase()
    if (arg && arg !== 'on' && arg !== 'off' && arg !== 'status' && arg !== 'log') {
      return { text: 'usage: /ask on | off | status | log', isTextDisplayOnly: true }
    }
    if (arg === 'log') {
      const opened = await $.ui.open({ id: LOG_PANE, title: LOG_TITLE })
      return { text: opened.isPlaced ? 'ask log pane open.' : `ask log pane waits: ${opened.reason}`, isTextDisplayOnly: true }
    }
    const sid = await $.session.id()
    if (arg === 'on' || arg === 'off') {
      await update($, enabled, () => arg === 'on')
      $.ui.status(arg === 'on' ? 'ask: on' : undefined)
      jobs.delete(sid)
    }
    const isEnabled = await read($, enabled)
    const n = (await read($, exchanges)).length
    return { text: `ask mode ${isEnabled ? 'ON' : 'off'} for this session (${n} exchanges kept).`, isTextDisplayOnly: true }
  })

  on('prompt.submit', async ($, e, next) => {
    if (!(await read($, enabled))) return next(e)
    const sid = await $.session.id()
    jobs.delete(sid)
    if (e.command) {
      // A command that asks the model would send the session; a local one (like /ask) starts no turn.
      jobs.set(sid, { kind: 'refuse', why: `/${e.command.name} needs the full session, so ask mode did not send it. Run /ask off first.` })
      return next(e)
    }
    // Our own re-queued prompt is bound by the second prompt.submit hook below.
    if (e.origin.kind === 'plugin' && e.origin.name === 'ask-router') return next(e)
    if (e.origin.kind === 'task-notification') {
      // Only ">> " turns start main-session background tasks (the tools route is its own process),
      // so the task's news joins that full-history thread. Mid-turn, it folds into the running turn.
      if (e.turnId) return next(e)
      jobs.set(sid, { kind: 'question', question: e.text, mode: 'bypass' })
      const entered = await next(e)
      if (entered.drop !== undefined) jobs.delete(sid)
      return entered
    }
    if (e.origin.kind !== 'composer' && e.origin.kind !== 'sdk') {
      // Not typed by the user: never admitted, so no model (and no tool) reads it. The user still sees it here.
      return { drop: `ask mode held a ${e.origin.kind} message and sent it to no model: ${e.text.slice(0, 500)}` }
    }
    const { mode, question } = parsePrefix(e.text)
    let files: string[] = []
    if (e.attachments?.length && mode !== 'bypass') {
      // A throw here would let the prompt through bare, so any failure is a drop.
      const saved = await saveAttachments($, e.attachments).catch((err: unknown) => ({ error: String(err) }))
      if ('error' in saved) {
        return { drop: `ask mode could not read an attachment (${saved.error}). Prefix with ">> " to send it with the full session.` }
      }
      files = saved.files
    }
    // A prompt typed mid-turn would fold into the running turn; re-queue it as its own turn instead.
    if (e.turnId) {
      // A ">> " prompt's attachments live only in this submission; the others were saved to files above.
      if (mode === 'bypass' && e.attachments?.length) {
        return { drop: 'ask mode cannot queue ">> " attachments mid-turn. Send it again after this turn ends.' }
      }
      // The host refuses a submit from inside prompt.submit; a timer is a later event, and the submit waits for idle.
      const entry: Requeued = { text: e.text, files }
      requeued.set(sid, [...(requeued.get(sid) ?? []), entry])
      void $.clock.after(1, () => {
        void (async () => {
          entry.sentAt = await $.clock.now()
          const r = await $.prompt.submit({ text: entry.text, asUser: true })
          if (r.drop !== undefined) {
            dropRequeued(sid, entry)
            $.ui.toast(`ask: your queued prompt was not sent: ${r.drop}`)
          }
        })()
      })
      return { drop: 'ask: queued, answers next' }
    }
    jobs.set(sid, { kind: 'question', question, mode, files })
    // Text passes unchanged: if the engine queues and re-raises this prompt, the prefix must still parse.
    const entered = await next(e)
    if (entered.drop !== undefined) jobs.delete(sid)
    return entered
  })

  // $.prompt.submit skips the hook that made the call but reaches this plugin's other hooks, so this one binds
  // a re-queued prompt to its own turn. It does nothing for any other prompt.
  on('prompt.submit', { origin: { kind: 'plugin', name: 'ask-router' } }, async ($, e, next) => {
    if (!(await read($, enabled))) return next(e)
    const sid = await $.session.id()
    const entry = (requeued.get(sid) ?? []).find(x => x.text === e.text)
    if (entry) dropRequeued(sid, entry)
    jobs.set(sid, { kind: 'question', ...parsePrefix(e.text), files: entry?.files ?? [] })
    const entered = await next(e)
    if (entered.drop !== undefined) jobs.delete(sid)
    return entered
  })

  on('turn.step', async function* ($, e, next) {
    if (e.agentId || e.index !== 0 || !(await read($, enabled))) return yield* next(e)
    const sid = await $.session.id()
    let job = jobs.get(sid)
    jobs.delete(sid)
    if (!job && requeued.get(sid)?.length) {
      const now = await $.clock.now()
      const live = (requeued.get(sid) ?? []).filter(x => x.sentAt !== undefined && now - x.sentAt <= REQUEUE_TTL_MS)
      for (const stale of (requeued.get(sid) ?? []).filter(x => x.sentAt !== undefined && !live.includes(x))) dropRequeued(sid, stale)
      // Ownership, not freshness: bind only when this turn's own newest user row is exactly the queued text.
      const mine = live.length ? await newestUserText($) : undefined
      const entry = live.find(x => x.text === mine)
      if (entry) {
        dropRequeued(sid, entry)
        job = { kind: 'question', ...parsePrefix(entry.text), files: entry.files }
      }
    }
    if (job?.kind === 'question' && job.mode === 'bypass') return yield* next(e)

    if (!job || job.kind === 'refuse') {
      // Fail closed: never guess the question from the transcript.
      const text = `ask: ${job ? job.why : 'this turn has no question bound to it (the mod reloaded, or an internal turn). Nothing was sent. Resend your question.'}`
      yield { kind: 'text', index: 0, text }
      yield { kind: 'stop', stopReason: 'end_turn', usage: null }
      return result(e, text)
    }

    try {
      const { question, mode, files = [] } = job
      const all = await read($, exchanges)
      const notes = mode === 'none' ? [] : await fetchRecalledNotes($, question, sid)
      const shownIdx = mode === 'none' ? [] : gateCandidates(question, all)
      const shown = shownIdx.map(i => all[i]).filter((x): x is Exchange => x !== undefined)

      const g = await $.model.complete(
        { model: GATE_MODEL, prompt: routingPrompt(question, shown, notes), maxTokens: 200, effort: 'low' },
        { signal: next.signal },
      )
      const choice = parseContextChoice(g.isAnswered ? g.text : '', shown.length, notes.length)
      const prevIdx = choice.prev.map(i => shownIdx[i - 1]).filter((i): i is number => i !== undefined)
      if (mode === 'include-previous' && all.length && !prevIdx.includes(all.length - 1)) prevIdx.push(all.length - 1)
      const prev = prevIdx.map(i => all[i]).filter((x): x is Exchange => x !== undefined)
      const picked = choice.recall.map(i => notes[i - 1]).filter((n): n is RecalledNote => n !== undefined)
      // Attachments are files only claude -p can Read, so they force the tools route.
      const route = choice.needsTools || files.length ? 'agent' : 'direct'
      yield { kind: 'text', index: 0, text: traceLine(prevIdx.map(i => i + 1), picked.map(n => n.ref), route) + '\n\n' }

      let answer: string | undefined
      let failure: string | undefined
      if (route === 'agent') {
        // A separate headless process: its own context and permission checks, so no main history is read.
        const prompt = promptWithContext(withFiles(question, files), prev, [
          ...picked.map(n => n.line),
          ...(picked.length ? ['Fetch full text with the total-recall MCP `get` tool (table, id) only if needed.'] : []),
        ])
        ;({ answer, failure } = await runAgent($, question, prompt, files))
      } else {
        const full = await Promise.all(picked.map(n => fetchNoteText($, n)))
        const c = await $.model.complete(
          { model: ANSWER_MODEL, prompt: promptWithContext(question, prev, full), maxTokens: 8000 },
          { signal: next.signal },
        )
        if (c.isAnswered) answer = c.text
        else failure = `ask-router: no answer (${c.reason})`
      }
      // The user moved on: keep nothing from an abandoned answer.
      if (next.signal.aborted) return result(e, '')

      const shownText = answer ?? failure ?? ''
      if (answer !== undefined) {
        const a = answer
        await update($, exchanges, list => [...list, { q: question, a }].slice(-MAX_EXCHANGES))
      }
      yield { kind: 'text', index: 0, text: shownText }
      yield { kind: 'stop', stopReason: 'end_turn', usage: null }
      return result(e, shownText)
    } catch (err) {
      const text = `ask-router failed: ${String(err)}. Nothing was sent with session history.`
      yield { kind: 'text', index: 0, text }
      yield { kind: 'stop', stopReason: 'end_turn', usage: null }
      return result(e, text)
    }
  }).catch(async function* ($, e, next) {
    // Reached on a throw outside the try (a failed state read) or a budget overrun.
    // next.called: the hook had already handed the turn to the engine, so replaying it changes nothing.
    if (next.called || e.agentId || e.index !== 0) return yield* next(e)
    // Ask mode unknown (its state cannot be read) counts as on: fail closed.
    const isAskOn = await read($, enabled).catch(() => true)
    if (!isAskOn) return yield* next(e)
    const text = 'ask-router: the answer failed; nothing was sent with session history.'
    yield { kind: 'text', index: 0, text }
    yield { kind: 'stop', stopReason: 'end_turn', usage: null }
    return result(e, text)
  })

  on('ui.render', { component: 'Pane', requestId: LOG_PANE }, async ($, e) => {
    const { Box, Text } = $.ui.resolve(e)
    const lines = await read($, log)
    const room = Math.max(1, e.props.scroll.bodyRows)
    const cols = Math.max(20, e.props.bodyColumns)
    const latest = lines.at(-1)?.run
    return (
      <Box flexDirection="column">
        {lines.length === 0 && <Text dimColor>No claude -p runs yet. One starts when ask takes the tools route.</Text>}
        {lines.slice(-room).map(l => (
          <Text dimColor={l.run !== latest} bold={l.text.startsWith('──')}>
            {l.text.length > cols ? `${l.text.slice(0, cols - 1)}…` : l.text}
          </Text>
        ))}
      </Box>
    )
  })
}
