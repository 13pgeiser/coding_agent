# Console output

The loop (`coding_agent/agent.py`) renders with the
[`rich`](https://github.com/Textualize/rich) library so the three kinds of
console output are visually distinct, and so a tool's *command output* and the
model's *reasoning* never blur together:

- **Reasoning** is shown in its own **titled panel** (``Thinking``, blue
  border), and it is **live**: the panel is rendered as soon as the *first*
  reasoning fragment arrives and updated in place on every later fragment (a
  `rich` `Live` display inside `_run_completion`), so a long thinking phase
  visibly progresses instead of making the model look stuck; the completed
  panel is left in place when the step's stream ends. It is **not** rendered
  inline: the model thinks *before* it calls a tool, so inline reasoning would
  stream in *before* the tool-output panel and bleed into it -- the exact blur
  this loop's design warns against. Keeping it in its own panel, *before* the
  tool call, means "thinking" is always visually distinct from "tool output"
  and is never double-printed. Reasoning fragments are handled under both
  conventions -- OpenAI o-series expose ``delta.reasoning`` while llama.cpp-style
  proxies (this repo's local proxy) surface each fragment under
  ``delta.model_extra["reasoning_content"]`` -- so live reasoning displays
  either way. The panel **scrolls instead of freezing**: once the reasoning
  outgrows the console it keeps the **tail** visible (the newest lines, like
  ``tail -f``) rather than showing a frozen head -- `rich`'s own `Live`
  cropping would truncate it, so the renderable in
  `thinking_panel.py:ScrollingPanel` clips itself to the console height and the
  `Live` display runs with `vertical_overflow="crop"`. A console too small to
  fit a border, a title and one body line (and a non-terminal stdout, which
  hands no console at all) gets the plain, non-scrolling panel. On a non-terminal
  stdout (pipes, captures, tests) `rich` degrades gracefully: no in-place
  redrawing happens and the completed panel is simply printed once the stream
  ends.
- **Per-step wait spinner.** While a step waits on the proxy -- before any
  streamed fragment has arrived -- the console shows a subtle animated `rich`
  spinner with a live elapsed-time readout (a `Live` display with
  `auto_refresh`, e.g. `⠋ Step 1 · waiting for the model 12.3s`), so the loop
  never looks silent or stuck between steps. The spinner is handed over to the
  live `Thinking` panel the moment reasoning starts streaming, and it is
  skipped entirely on a non-terminal stdout (pipes, captures, tests), where
  the output is unchanged.
- **Steps** are grouped with a `Coding Agent` horizontal rule and a per-step
  call line (`Step N Calling tool(args)`); every tool call and its result is
  wrapped in a coloured **panel** with a title (`Step N · tool output`), and the
  output text is shown inside the panel body. This is the primary visual
  separation between command output and reasoning. The call line's JSON
  arguments are shown in **yellow** (`[yellow]({args})[/yellow]`, escaped so
  brackets in arguments cannot break Rich markup), and `run_shell` output is
  coloured per section -- **`STDOUT` green, `STDERR` red** (bold labels; the
  `STDOUT so far:` / `STDERR so far:` timeout sections match too, and all other
  tools' results pass through unstyled). See `agent.py:_style_tool_output`.
- **Per-step context usage** (`Step N Context: used / max tokens (pct%)`) is
  shown **inside the box**, as the *footer* of each step's panel (the bottom
  border of the tool-output box, left-aligned; the final answer panel carries
  it too) so you always see how close the loop is to the proxy's context
  window, right next to the output it belongs to; it prefers the proxy's own
  usage number (see [compaction.md](compaction.md)). At 90% of the window the
  subtitle turns **yellow** (`Context nearly full`), at or over it **red**
  (`Context OVER the window`), and the step is logged at `WARNING` -- a
  percentage the operator should act on has to look like one.
- **The final answer** (the model's closing, tool-call-free turn) is shown in
  its own titled panel.
- **Proxy discovery** (context window / reasoning support) is printed as
  dimmed `[dim]…[/dim]` status lines up front; a reasoning effort the model does
  not support is reported as a yellow `Warning` line (and never stops the run --
  see [model-discovery.md](model-discovery.md)).

Console markup (`[b]`, `[dim]`, etc.) and Rich panels are produced directly;
pytest's `capsys` capture strips the markup tags, so tests assert on the plain
text Rich renders rather than the markup.