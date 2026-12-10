# Context window and compaction

The loop talks to a proxy whose **context window** (in tokens) is discovered
once up front via `coding_agent/proxy.py:resolve_max_context`, which prefers
the OpenAI-standard `context_window` field, then `max_model_len` (the field
vLLM-style proxies expose), then `context_length` (the field **FastFlowLM** and
the LM Studio / Ollama-style servers it resembles expose), then llama.cpp's
`meta.n_ctx`, and finally `meta.n_ctx_train` (the model's *trained* window,
which llama.cpp reports for a model loaded with a smaller `n_ctx`; the loaded
window wins when both are present, since that is the budget the server honours).
A field is read as an attribute *or* out of the SDK model's `model_extra` — the
SDK's `Model` schema declares only `id` / `created` / `object` / `owned_by` /
`shutdown_date`, so every proxy-specific field arrives as an *extra*, and that
is what makes a name outside the SDK's own vocabulary discoverable at all. (A
model exposing **none** of the five is still a hard error, not a guessed default
-- the budget must be the proxy's real one.)

`context_length` was the rung that was missing: FastFlowLM's `/v1/models` entry
is `{"id": "qwen4:35b-a3b", "owned_by": "FastFlowLM", "backend": "flm",
"context_length": 131072, "capabilities": ["completion", "tools", "vision",
"thinking"], "supported_parameters": ["tools", "tool_choice", "reasoning"]}` --
no `context_window`, no `max_model_len`, no `meta` -- so a run against it aborted
at startup with `RuntimeError: proxy model 'qwen4:35b-a3b' exposes neither
...`, before a single completion was sent. It is checked *last* of the three
top-level names because it is the least specific one: a model that also reports
`context_window` / `max_model_len` is still read through those.

`config.py:MAX_CONTEXT` is an **upper bound on that discovered window**, not a
second source for it: the loop uses `min(discovered, MAX_CONTEXT)`, so it can
only make the budget *smaller*, never invent a window the proxy did not report
(`None` / `0` disables the cap and runs against the full discovered window).
The default is `262144` (256K): llama.cpp models routinely report huge windows
(Qwen4-35B reaches 1048576, and llama.cpp reports the *loaded* `n_ctx` first),
and letting the conversation grow to a million tokens is slow to serve, heavy on
KV cache, and -- when the server was started with a smaller `--ctx-size` -- not
what the server will actually honour.

Token counts use [`tiktoken`](https://github.com/openai/tiktoken) via
`coding_agent/tokenizer.py:count_tokens`, so the budget accounts for the *full*
payload (system prompt, user turn, every assistant message and tool result,
including tool-call ids/names/arguments), not just the latest turn. Counting runs
with `disallowed_special=()`: everything counted is model or tool *output*, which
can contain text that collides with an encoding's special tokens (a traceback
quoting `''`, for instance), and tiktoken raises on that by default -- which
would crash the loop from inside compaction rather than merely mis-counting.

As history grows the loop keeps a **safety budget**: while
`max_context - COMPACT_MARGIN` tokens remain it runs freely; once the budget is
spent it compacts (compressing older turns) before requesting the next step.

## The budget

- **Compaction margin** is configurable in `config.py:COMPACT_MARGIN` (default
  `32768`). It is a *floor*, not the whole margin: `config.py:COMPACT_MARGIN_FACTOR`
  (default `0.05`) adds 5% of the payload on top, because the gap the margin has
  to cover is **proportional to the payload**, not constant.
  `config.compact_budget(max_context, payload_tokens)` is the single definition
  of the budget, capped so the margin can never eat more than half the window.
- **The trigger measures what the proxy measures** (`config.py:TRUST_PROXY_TOKENS`,
  default `True`). The loop has *two* token counts and they disagree, by an
  amount that **grows with the payload**: a run measured `cl100k_base` at
  **228,715** while the proxy reported `prompt_tokens=268,907` for the very same
  conversation -- a 17.5% gap, **40,192 tokens** the budget check did not know
  about. The proxy's number includes what the messages do not: the tool schemas,
  the chat template's control tokens and the reasoning scaffolding, all rendered
  per turn. Deciding on the *local* count meant `COMPACT_MARGIN` (32,768) was
  smaller than that discrepancy, so the margin was **consumed by the miscount**:
  the loop concluded it still had ~700 tokens of headroom and ran on -- 500
  steps, past the 262,144 window it was protecting, with the console printing
  `102.8%` and **compaction never firing once**. `agent.py:PayloadSize` is now
  the single source of truth for "how big is this payload": it keeps the largest
  `prompt_tokens` the proxy has reported plus the turns appended since, and both
  the compaction trigger (`_maybe_compact(used_tokens=...)`) and the per-step
  display read it, so the percentage the operator sees is the number the loop
  acts on. Set to `False` for the old tiktoken-only behaviour. The *strategies*
  still measure `messages` with tiktoken (what the proxy sees cannot be edited
  message by message); only the decision to compact at all is taken on the
  proxy's number. `tests/test_context_budget.py` pins this with the run's own
  numbers.
- **A step at or over the context window is loud.** A run printed
  `step 500 context: 269,418 / 262,144 tokens (102.8%)` at `INFO` in dim grey
  and carried on for 125 more steps, so the display now escalates: at 90% of the
  window the subtitle turns **yellow** (`Context nearly full`), at or over it
  **red** (`Context OVER the window`), and `_log_context` writes that step at
  `logging.WARNING` naming the fact that the proxy may reject the request.
- **Tool-output margin** is a separate, much smaller budget,
  `config.py:OUTPUT_MARGIN` (default `16384`): every tool result is bounded to
  it before it is fed back to the model -- an over-budget result is *condensed*
  to a bounded head/tail summary, not discarded (see [robustness.md](robustness.md)).
- **Condensation bounds** live in `coding_agent/compaction.py`:
  `SHRINK_HEAD_CHARS` / `SHRINK_TAIL_CHARS` (the head and tail a condensation
  may keep), `SHRINK_MAX_TOKENS` (the ceiling on one condensed result), and
  `SHRINK_MAX_PASSES` (how many tool results one condensation sweep gives up
  on).
- **Per-step context display.** After every step the loop shows
  `Step N Context: used / max tokens (pct%)` as the *footer* of the step's panel.
  The number is the proxy's own where possible: `_run_completion` requests
  `stream_options: {"include_usage": true}` so the proxy reports a
  `CompletionUsage` in the final stream chunk, and the loop shows
  `usage.prompt_tokens` plus the tokens that step appended (counted locally).
  When the proxy reports no usage -- or rejects the `stream_options` parameter
  outright (the request is retried once without it, a dim status line is
  printed, and `stream_options` is disabled for every later step) -- the loop
  falls back to counting the whole conversation locally with tiktoken.

## The strategy ladder

Compaction is scored, not hard-coded. `coding_agent/compaction.py` offers
**four** strategies and picks the one most likely to let the task continue
correctly, then falls down it until one lands:

- **`summarize`** (score 90) — asks the model to write a prose summary of the
  older turns (highest-success when the proxy supports reasoning, since it
  preserves the most task intent).
- **`trim`** (score 60) — deterministically drops the oldest turns until the
  payload actually fits within the budget (the system prompt, the user task, and
  a replay-valid recent suffix are always kept), and when there is no droppable
  turn left it **condenses the tool results of the protected suffix** instead of
  reporting a compaction that did not happen. Chosen when summarization is
  unavailable, *and* used as the fallback whenever `summarize` fails.
- **`shrink_recent_tools`** (score 20) — condenses the oversized tool results
  *inside* the protected recent suffix, largest first, asking the proxy for a
  summary of each output and falling back to a deterministic head/tail
  condensation (the beginning identifies the command, the end carries the error).
- **`condense_recent_tools`** (score 10) — the last rung: the same condensation,
  deterministic only (no proxy round trip), squeezing every result in the
  protected suffix -- including the newest one -- down to what the budget leaves
  room for. It scores last because it gives up verbatim output, but it is what
  makes the ladder *terminate*.

The scores live in `compaction.py:STRATEGIES` / `score_strategy`.

All four protect a **replay-valid suffix**, not "the last message". Compaction
runs at the start of a step, where the conversation always ends on the previous
step's last tool result — an OpenAI-compatible API rejects a `tool` message that
does not answer a preceding assistant `tool_calls` message, so the protected tail
is that run of trailing tool results *plus* the assistant turn whose calls they
answer, and the user task (index 1) is always kept. Getting this wrong used to
orphan the last tool result, so the step after compaction was rejected; since
compaction mutates the conversation in place after the last checkpoint write,
every later resume replayed the same state and hit the same rejection — a
deterministic crash loop.

**The strategies agree on what may be dropped.** They all build their output
from `compaction.py:_old_turns`, the single definition of the head (system
prompt + task), the droppable middle, and the replay-valid tail, so no strategy
can invent its own idea of what the proxy must still see.

**Success is verified in tokens, not messages.** `compact_conversation` raises
unless the strategy made the conversation smaller -- in payload tokens, or in
message count -- and never grew it. The loop re-measures the payload with
tiktoken *after* compaction.

## An over-budget conversation is compacted, not abandoned

The reported dead end -- *"the protected recent turn(s) are too large to drop,
so it cannot be compacted to fit within the proxy's context window"* -- had
three causes, and each is now fixed:

- *The suffix could not be shrunk.* A single oversized tool result inside the
  protected suffix used to be untouchable, so `trim` dropped every droppable
  turn and still reported success on a payload that did not fit (`trim` condenses
  the suffix now -- `compaction.py:_condense_within_budget`), and the condensing
  rungs exist for the same job when `trim` is not the chosen strategy.
- *The summary was judged by its length.* `_MIN_SUMMARY_RATIO` rejected any
  summary shorter than 5% of the payload it replaced -- so the concise reply a
  model asked to "keep it concise" always produced was scored as *truncated*, the
  intent-preserving strategy never ran on a long conversation, and every
  compaction degraded to a blind trim. A summary is now judged on what the
  **reply itself** reports (`_looks_truncated`: a `finish_reason` of `length`,
  an explicit truncation marker, or prose that stops mid-sentence when it was
  long enough for the proxy to have run out of room) -- never on how short it is.
  A bare `...` is *not* a truncation marker: ellipses are ordinary prose, and the
  note a condensed tool result carries starts with one.
- *The compaction was unboundedly slow.* Every candidate re-counted the whole
  payload per message, so a compaction on a long conversation spent minutes of
  CPU inside a single step (a compaction that looked exactly like a hang). The
  payload is now measured once per condensation sweep, `SHRINK_MAX_PASSES`
  (default 8) bounds how many tool results a sweep gives up on, `count_tokens`
  memoises its results (`tokenizer.py`), and a summarization request is refused
  when the payload it is asked about is larger than `_SUMMARY_MAX_INPUT_FACTOR`
  (4) times the completion it may ask back for.

When the conversation *still* does not fit -- the system prompt, the task and
the replay-valid recent turn(s) are larger than the budget on their own -- the
loop says so (`CompactionResult.within_budget` is `False`, and the console
prints a warning naming the strategy it used) and **continues on the reduced
payload** rather than throwing the run away. A *non-positive* budget (the margin
larger than the window) is reported as such -- "no compaction can make this fit"
-- instead of pretending the conversation could not be compacted.

## A failed strategy is a fallback, never a dead run

`summarize` is the only strategy that talks to the proxy, and a local proxy
fails in every way a local proxy can: a 5xx, a connection reset, a timeout, a
rejected parameter, a reply with no `choices`, an empty or non-text reply, a
reply that looks truncated. None of that may abort the session, because `trim`
and the two condensing rungs need no proxy cooperation to work:

- `_summarize_with_model` normalises **every** failure to
  `compaction.CompactionError` (a `RuntimeError` subclass, so existing
  `except RuntimeError` keeps working), chaining the original exception
  (`raise ... from e`) so the log still shows what the proxy did. The reply is
  read defensively (`_reply_text` / `_field` / `_text_of`): no `choices`, a
  dict-shaped message, a raw-completion `text` field, a `bytes` content, a
  `None` content — all become "no usable summary", never an `IndexError` or an
  `AttributeError`.
- The summarization request is refused **before** it is sent when the older
  turns do not fit inside the budget together with the summary prompt.
- `compact_conversation` walks the candidates in score order and catches
  `Exception` — not just `RuntimeError` — around each one, so a strategy that
  fails with *any* type is scored as failed and the next candidate is tried.
  Only when every candidate fails does an error reach the loop, and it names
  every failure. The result records them too (`CompactionResult.failures`).
- Every candidate is **verified before it is committed**: it must make the
  conversation smaller, must not grow the payload in tokens, must not orphan a
  `tool` result (`_replay_valid`), and must report a self-consistent result.
  The conversation is only rewritten once one of them passes, so a compaction
  that cannot work leaves the history exactly as it was.
- `agent.py:_maybe_compact` then catches `Exception` (not only `RuntimeError`)
  around `compact_conversation`: the failure — with its traceback — is logged, a
  `Compaction warning: <Type>: <message>` line is printed, and the loop
  continues. `KeyboardInterrupt` / `SystemExit` are `BaseException` and are
  deliberately *not* swallowed, so the loop's Ctrl-C handling still applies.
- The reasoning-support probe that runs right before compaction is a live proxy
  call too, so a failing probe is logged and treated as "not supported" (i.e.
  `trim`) instead of killing the run.

The chosen strategy is reported on the console (e.g.
`Proxy compacted (trim): dropped oldest turn(s)...`), and a failed compaction is
non-fatal (the loop warns rather than aborting).

**Forced compaction** (`run_agent(..., force_compact=True)`, the `/compact`
command) runs the same ladder with the same guarantees before the *second* step,
even while the payload still fits the budget -- compaction needs the first
step's turns to compress. A forced compaction that fails is a warning, never a
dead run.

## Public API

Precise token counting (`coding_agent/tokenizer.py:count_tokens`,
`tokens_in_messages`) and compaction (`coding_agent/compaction.py`) are exposed
from the package namespace.