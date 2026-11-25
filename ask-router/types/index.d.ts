export type Exchange = { q: string; a: string }

declare module 'claude-code' {
  interface PluginState {
    'ask-router': { enabled: boolean; exchanges: Shaped<Exchange[]> }
  }
}
