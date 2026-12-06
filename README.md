# ask

Ask many unrelated questions in one Claude Code session without `/clear`. Each question gets a fresh answer. Earlier messages go to the model only when they matter for the new question, or when you ask for them.

The repo has two parts:

- **ask-router**: a Claude Code plugin that adds `/ask` mode to a session.
- **ask**: a small terminal CLI that does the same with Claude, Codex or opencode as the backend.

## Install the plugin

In a Claude Code terminal session:

```
/plugin install ask-router --marketplace sharath-c-s/ask
```

Type `y` to add the marketplace, then pick a scope (user scope loads it in every session). Then run `/reload-plugins` or start a new session.

Requirements: Claude Code with plugin hooks (mods) support, and `python3` on `PATH`.

## Use

| Type | Do |
|---|---|
| `/ask on` | Turn on ask mode for this session |
| `/ask off` | Turn it off (normal Claude Code again) |
| `/ask status` | Show the state and how many exchanges are kept |
| `/ask log` | Open the side pane that streams each `claude -p` run (tool calls, results, cost). It also opens by itself on a wide terminal |
| `question` | Ask; the router picks the context |
| `+ question` | Also send the previous exchange |
| `- question` | Send no context at all |
| `>> question` | One normal turn with the full session history |

Each answer starts with a trace line, for example `ask · ctx: prev#2, events#123 · direct`. It names exactly what was sent:

- `prev#N`: an earlier exchange of this session.
- `events#…` or `observations#…`: a note from total-recall (see below).
- `direct`: one model call, no tools.
- `agent`: a separate `claude -p` run with tools, for questions that read files or run commands.

## How it works

1. When ask mode is on, the plugin answers each turn itself. Claude Code sends no request with the session history.
2. A local filter picks candidate earlier exchanges: the ones that share words with the question, plus the newest one when the question is a short follow-up ("and chile?", "why?").
3. A small model (haiku) picks which candidates and notes the answer needs, and whether the question needs tools.
4. The answer comes from sonnet, with only the selected context. The tools route runs `claude -p --model sonnet` in a separate process, so the main session is never read.

Models: haiku for the routing decision, sonnet for answers. Change `GATE_MODEL` and `ANSWER_MODEL` at the top of `ask-router/hooks/register.ts`.

## Safety rules

The plugin fails closed. In ask mode:

- A turn that the plugin cannot tie to a question you typed answers with an error. Nothing is sent.
- Background task notifications get a normal full-history turn: only `>> ` turns start such tasks, so the follow-up belongs to that thread.
- Other messages you did not type (other sessions, other plugins, scheduled prompts) are held. You see their text, but no model gets it. Use `>> ` or `/ask off` to act on them.
- Slash commands that ask the model (skills, `/review`) do not run. Run `/ask off` first.
- Attachments (pasted images, PDFs) are saved to the plugin's data folder and sent to the `claude -p` tools route, which reads them with the Read tool. With `>> ` they go to the main model as usual.
- A prompt typed while an answer runs is queued and runs as its own turn, with its prefix.

## Optional: total-recall notes

If you use [total-recall](https://github.com/sharath-c-s/total-recall), a local SQLite index of past agent sessions at `~/.total-recall/recall.db`, the router also offers up to 3 matching past notes to the routing model. The current session's own rows are excluded. Without total-recall, this step finds nothing and everything else works the same.

## Limits

- No streaming: an answer appears when it is complete.
- Esc stops the display, but an `agent` run keeps going in the background for up to 10 minutes. Its answer is discarded.
- In a `>> ` turn, Claude can copy the `ask · ctx` line from earlier answers. That line is not a real trace.
- `/ask on` does not survive a restart or `--resume`.

## The CLI

`ask-router/scripts/ask.py` is also a standalone CLI. Link it onto your `PATH`:

```
ln -s "$PWD/ask-router/scripts/ask.py" ~/.local/bin/ask
```

```
ask                         # REPL
ask "question"              # one question (claude backend, sonnet)
ask -b codex "question"     # codex backend, its default model
ask -b opencode "question"  # opencode backend
ask -n "question"           # no context
ask -c "question"           # include the previous exchange
ask --dry-run "question"    # print the prompt, send nothing
```

In the REPL: `/b <backend>`, `/m <model>`, `/n <question>`, `/c <question>`, `/q`. The previous exchange is used automatically only inside one REPL session, for a short question that starts with a follow-up word. Files live in `~/.ask` (`ASK_HOME`).

`ask --hits-json -- "question"` prints the total-recall matches as JSON. The plugin uses it.

## Tests

```
cd ask-router/scripts && python3 -m unittest
claude plugin test ask-router
```

## License

MIT
