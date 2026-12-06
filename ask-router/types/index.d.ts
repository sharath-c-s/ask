export type Exchange = { q: string; a: string }
/** One line of the agent-run log pane; `run` numbers the claude -p run it came from. */
export type LogLine = { run: number; text: string }

declare module 'claude-code' {
  interface PluginState {
    'ask-router': { enabled: boolean; exchanges: Shaped<Exchange[]>; log: Shaped<LogLine[]> }
  }
}
