"""Package configuration.

The agent loop talks to a *local* OpenAI-compatible LLM proxy (e.g. vLLM,
llama.cpp, FastFlowLM, or text-generation-inference) rather than a real API
endpoint. Everything the loop needs to reach that proxy lives here so it can be
tuned in one place.
"""

import os

from openai import OpenAI


# The proxy must be running and reachable here before the agent runs.
#
# ``OPENAI_BASE_URL`` (the environment variable the OpenAI SDK itself reads)
# overrides it, so a second engine on another port can be run *without editing
# this file*: ``OPENAI_BASE_URL=http://localhost:9932/v1 python main.py`` points
# the whole agent -- the client, discovery, and the "not reachable" message --
# at that engine, and the compiled binary the same way (a deployment must not
# need this repository's source to be re-pointed). Without it the address below
# is used; there is no other fallback and no config file to point elsewhere.
def _base_url_from_env() -> str:
    """Return the proxy address: ``OPENAI_BASE_URL`` when set, else the default.

    Read at import time by the client built at the bottom of this module. An
    unset *or blank* variable falls back to the default: an empty ``base_url``
    is not a place to reach a proxy, and the SDK treats one as "not set" anyway.
    """
    override = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    return override or "http://localhost:9931/v1"


BASE_URL = _base_url_from_env()

# The API key is only required by the SDK; it is ignored by the local proxy.
API_KEY = "ignored-locally"

# The model name to request from the proxy.
#
# Set this to a specific string to ask the proxy for that model, or to ``None``
# to *auto-discover*: when ``None`` the loop asks the proxy which model(s) it
# exposes and uses the first (see ``coding_agent.proxy.resolve_model``), so it
# runs against whatever proxy is running at ``base_url`` without a hardcoded
# name. ``None`` is the default -- auto-discovery is the whole point of talking
# to a local proxy rather than a hosted API.
MODEL: str | None = None

# Reasoning effort for models that expose it (e.g. OpenAI o-series / dedicated
# reasoning models).
#
# This is only a *preference*: the level actually sent is negotiated with the
# proxy at startup (see ``coding_agent.proxy.resolve_reasoning_effort``), which
# sends it only when it can be verified as supported -- from the efforts the
# model advertises (``reasoning_efforts`` / ``supported_reasoning_efforts``) or,
# when the model advertises none, by probing the model with a throw-away
# completion. A model whose chat template rejects the level (e.g. Qwen4-35B,
# whose template accepts only xhigh/high/low/off and refuses an absent level)
# would fail *every* completion, so instead of sending it blind the loop falls
# back to a level the model accepts, or sends no effort at all and lets the model
# use its own default -- warning the operator rather than stopping the run.
# ``"high"`` is the default: depth over speed, since the level is only sent
# when the proxy verifies it as supported (and a refused level degrades to
# none rather than failing the run).
REASONING_EFFORT = "high"

# Upper bound (in tokens) on the context window the loop will use, or ``None`` /
# ``0`` to use whatever the proxy reports with no cap.
#
# The proxy's real window is discovered at startup
# (``coding_agent.proxy.resolve_max_context``) and this is applied as a *cap* on
# top of it -- ``min(discovered, MAX_CONTEXT)`` -- so it can only ever make the
# budget smaller, never invent one the proxy did not report. Set it when a model
# is trained for a huge window but you want the loop to work inside a smaller
# one: llama.cpp models routinely report an ``n_ctx`` of 1M tokens (Qwen4-35B
# reaches 1048576), which means the loop would happily let the conversation grow
# to a size that is slow to serve, expensive in KV cache, and -- on a server
# started with a smaller ``--ctx-size`` -- not what the server will honour.
#
# It is *not* the compaction trigger: the loop still compacts at
# ``MAX_CONTEXT - COMPACT_MARGIN`` (see ``COMPACT_MARGIN``), and every tool
# result stays bounded by ``OUTPUT_MARGIN``. Set to 262144 (256K) so a model with
# a million-token window is used at a sane, fast budget; set it to ``None`` to
# run against the full window the proxy reports.
MAX_CONTEXT = 262144

# ``True``: the compaction trigger measures the payload the way the proxy does,
# not the way tiktoken does.
#
# The two counts disagree, and the disagreement is not a rounding error -- it
# grows with the payload. A run measured ``cl100k_base`` at 228,715 tokens while
# the proxy reported ``prompt_tokens=268,907`` for the very same conversation:
# a 17.5% under-count, i.e. **40,192 tokens** the budget check did not know
# about. ``COMPACT_MARGIN`` is 32,768, so that single miscount *consumed the
# entire margin*: the loop concluded it still had ~700 tokens of headroom and
# ran on -- past the 262,144 window it was protecting, and past the point where
# the console was already printing ``102.8%``. Compaction did not trigger for
# 500 steps, and by the time a later run did cross the budget the payload had
# grown so far that ``trim`` had almost nothing left to drop.
#
# The fix is to stop deciding on the *less* accurate of the two numbers. With
# this on, :func:`coding_agent.agent._maybe_compact` compares the payload
# against the budget using ``max(local_count, last_proxy_prompt_tokens)`` --
# whichever measurement says the conversation is bigger -- and the per-step
# display and the trigger then read the same number, so the percentage the
# operator sees is the one the loop acts on. Set to ``False`` for the old
# behaviour (tiktoken only), which is what made that run overflow silently.
TRUST_PROXY_TOKENS = True

# Upper bound on agent steps (one LLM round-trip + its tool executions each).
#
# It is the run's *backstop*, not its budget: it bounds what a runaway loop can
# cost (a model that keeps calling tools forever, an endless retry), and a run
# that reaches it is cut short -- everything else (the step counter, the
# checkpoint, the resume) keeps going from wherever the work stopped.
# Bumped to 500 so long-horizon tasks can finish without being cut short.
MAX_STEPS = 500

# How much of ``MAX_STEPS`` a run may consume before it must hand the remaining
# work back, or ``None`` / ``0`` to disable the guard entirely (run until the
# step cap, whatever the state of the conversation).
#
# Why a guard at all. A run does not usually *finish* because it ran out of
# steps -- it finishes because the model stopped asking for tools -- so the
# step cap is what a stuck or merely long task runs into, and running into it is
# the worst possible ending: the loop then prints "Stopped: Reached maximum
# steps", *deletes* the checkpoint, and the next start begins from scratch with
# nothing to go on. On the run that motivated this (426 steps, 1h50m, ~49M
# tokens of history re-sent against 144k tokens the model wrote -- 342x, because
# every step re-sends the whole conversation) the last thirty steps were the
# model re-running checks it had already run.
#
# What happens at the threshold (``config.py:STEP_WARN_FRACTION``, default
# 0.75): the loop stops spending the remainder on work that may not land and
# instead (1) warns the operator with the number of steps left, and (2) at the
# threshold itself writes a **handover**: the checkpoint is kept *and* an
# operator-facing ``handover.md`` is written next to it, holding the task, where
# the run stopped, how much of the budget is left, and the work log the loop has
# been keeping since the last handover (every tool call, its arguments and its
# result, and what the model decided to do about it). The *next* start then
# resumes the checkpoint as usual -- replaying the whole conversation to the
# model -- and additionally receives the handover as a user turn, so the model
# picks up the work with the notes its predecessor left, rather than rediscovering
# the repository from scratch (which is what a step budget actually buys).
#
# When the run does reach the cap, the checkpoint is **kept** (no longer
# deleted) and the same handover is written, so hitting the limit becomes a
# resumable handover instead of a dead end.
#
# The guard is reported on the console and in the log, and it never stops a run
# by itself: it only ever *adds* information to the next run. Set it to ``None``
# to get the old behaviour (run until ``MAX_STEPS``).
STEP_WARN_FRACTION = 0.75

# File (relative to the working directory) the run writes its handover notes to
# when it approaches ``MAX_STEPS`` or reaches it (see ``STEP_WARN_FRACTION``).
# Gitignored: it is transient per-run state, like ``log.txt`` and
# ``session.json``, and is regenerated (overwritten) by the next run that
# needs one.
HANDOVER_FILE = "handover.md"

# Cap on how many lines of a tool's output are printed to the console each step.
# The full output is always fed back to the model; this only bounds what a
# human watching the console sees. Start at 50 lines per tool result.
TOOL_OUTPUT_MAX_LINES = 50

# Upper bound on how long a single ``run_shell`` call may block before it is
# forcibly terminated. Set to 120 seconds so a wayward command can never hang
# the agent indefinitely. Configurable here in one place so operators can tune
# it without touching the tool implementation. When a command exceeds this, the
# whole process tree it started is terminated and a clear error is returned.
SHELL_TIMEOUT = 120

# Grace period (seconds) for the *bounded* waits the run_shell watchdog does
# after it has killed the command's process group: the post-kill join of the
# capture worker thread and the final wait for the child to exit. They are
# bounded because the kill is not absolute -- a grandchild that escaped the
# process group (double-fork, setsid, nohup/disown) can still hold the
# inherited pipe fds so `communicate` never sees EOF, and a direct child stuck
# in uninterruptible sleep (D state, e.g. blocked on NFS) cannot be SIGKILLed.
# In both cases the watchdog abandons the worker / treats the process as gone
# (logging it) rather than letting the agent hang forever.
SHELL_KILL_GRACE = 5

# Upper bound on consecutive *empty* assistant turns (reasoning with no
# content) the loop will retry before giving up. The loop treats a turn as the
# final answer only when it carries text; a turn that streams only reasoning and
# no content (e.g. some proxies finish with empty content after a "thinking"
# chapter) is not an answer, so the loop asks once more for the same turn. When
# the proxy keeps producing empty turns this cap stops an infinite retry and the
# loop falls back to showing the reasoning it did produce as the answer. Set to
# 1 (a single extra retry) as a modest safety net: enough to recover from a
# single dropped final-content chunk without letting a wedged proxy spin forever.
MAX_EMPTY_TURNS = 1

# Token margin that bounds how close to the proxy's context window the loop
# lets the conversation get before it compacts. While ``max_context - COMPACT_MARGIN``
# tokens remain the loop runs freely; once the budget is spent it compacts
# (compressing older turns) before requesting the next step. Set to 32768 so
# there is always a large chunk of recent history retained, and the model has
# room to request tools and stream a response without hitting the limit mid-turn.
# Configurable here in one place so operators can tune the retention/robustness
# trade-off without touching the loop.
COMPACT_MARGIN = 32768

# Fraction of the payload the compaction margin grows by, on top of
# ``COMPACT_MARGIN``, to cover the gap between ``cl100k_base`` and what the proxy
# actually renders.
#
# ``COMPACT_MARGIN`` is a fixed 32,768 tokens, but the *gap* is not: it is
# proportional to the payload (the tool schemas, the chat template's control
# tokens and the reasoning scaffolding are rendered per turn). A run measured
# tiktoken at 228,715 against the proxy's 268,907 -- a 17.5% gap that had eaten
# the whole margin, leaving the loop believing it had 661 tokens of headroom
# while it was 6,774 tokens past the window.
#
# With ``config.py:TRUST_PROXY_TOKENS`` on the proxy's own count is what decides,
# so this margin is belt-and-braces: it is what protects a run against a proxy
# that reports **no** usage at all (then the local count is all there is, and the
# fixed margin is a guess). Set to ``0.05`` -- the measured gap was 17.5% at 228k
# but a fifth of that is still a wide berth, and the margin grows with the
# payload instead of being a constant the gap can outgrow. ``0`` keeps the plain
# fixed margin.
COMPACT_MARGIN_FACTOR = 0.05


def compact_margin(payload_tokens: int = 0) -> int:
    """Return the compaction margin for a payload of ``payload_tokens`` tokens.

    ``COMPACT_MARGIN`` plus ``COMPACT_MARGIN_FACTOR`` of the payload -- never
    less than the fixed margin. The *caller* is responsible for not letting the
    margin eat the whole context window: ``compact_budget`` below does that, and
    a budget of zero would make every compaction report "nothing can be
    compacted" (which is what a small ``MAX_CONTEXT`` hit before this was
    careful).
    """
    margin = COMPACT_MARGIN
    if COMPACT_MARGIN_FACTOR > 0 and payload_tokens > 0:
        margin = int(margin + payload_tokens * COMPACT_MARGIN_FACTOR)
    return max(margin, 0)


def compact_budget(max_context: int, payload_tokens: int = 0) -> int:
    """Return the token budget a payload of ``payload_tokens`` must fit within.

    The single place the loop's context budget is computed
    (``max_context - compact_margin(...)``), so the trigger, the post-compaction
    check and the console can never disagree about what "fits" means.

    The margin is capped at half the window, so a small context (a test stub, or
    a model whose window is smaller than ``COMPACT_MARGIN``) still leaves a
    positive budget to compact *into*. A budget of zero or less would make every
    compaction report "no compaction can make this fit" and change nothing --
    the failure mode this guard exists to prevent.
    """
    margin = min(compact_margin(payload_tokens), max_context // 2)
    return max_context - margin


# Token budget for a *single tool's output*: no tool result is ever fed back
# to the model with more than this many tokens. It is deliberately much
# smaller than COMPACT_MARGIN, which guarantees an invariant the loop relies
# on: any single result -- no matter which of the eleven tools produced it and
# no matter how full the conversation already is -- always fits in the proxy's
# context window, and is always something compaction could still protect.
# Compaction can only drop the *older* turns (the replay-valid recent suffix
# -- trailing tool results plus their answering assistant turn -- is always
# kept), so a single result larger than the compaction budget would make the
# whole conversation uncompactable. Rather than letting a runaway output (an
# unbounded grep, a whole large file via read_file, a chatty run_shell) wedge
# the agent, an over-budget result is *condensed* to a bounded head/tail summary
# (``coding_agent.compaction.condense_tool_output``): the model keeps the
# beginning and the end of the output -- where the command, its first results and
# the error live -- is told how many tokens were dropped and how to ask for the
# rest with a smaller, more targeted call, and the conversation stays compactable
# by construction. The full output is always in the log, which is uncapped.
# Set to 16384 so even the largest single result stays a small fraction of a
# typical context window (while remaining well under COMPACT_MARGIN, which is the
# invariant that matters).
OUTPUT_MARGIN = 16384

# Upper bound (seconds) on how long a single proxy request may block before it
# fails, applied to every phase of the request (connect, read, write, pool).
# The SDK default leaves ``read`` at 600 s, so a *wedged* proxy (accepts the
# connection, then sends nothing) costs 10 minutes **per step** -- and with the
# default retries even more -- while the loop just waits. Bounding it here in
# one place means a stuck request fails fast and the loop can react. Set to 120
# seconds: plenty for a slow local model to stream a step, short enough that a
# wedged proxy cannot cost more than ~2 minutes per attempt.
TIMEOUT = 120.0

# Upper bound (seconds) on how long a single streamed completion may take in
# *total*: from the request being sent until the stream finishes. This is the
# bound for the "waiting for the model" phase -- the SDK's per-phase timeout
# (``TIMEOUT``) only fires between *chunks*, so a proxy that keeps trickling
# bytes (or that simply never finishes) can hold a step open forever; a run was
# once observed sitting in "waiting for the model" for ~10 hours with no output.
# When the limit is hit the stream is closed and the loop gives up on the step.
# Set to 1800 (30 minutes) -- long enough for a slow local model to finish a
# genuinely long generation, short enough that a wedged proxy cannot wedge the
# whole run overnight. ``None`` disables the bound.
STREAM_TIMEOUT = 1800.0

# How many times a *failed* proxy request is retried on top of the first
# attempt. The SDK default is 2 (three total attempts); with a bounded timeout
# a wedged proxy would then cost up to ~6 minutes per step. Retrying once keeps
# a single transient failure recoverable while bounding the worst case to two
# attempts (~4 minutes).
MAX_RETRIES = 1

# How many *consecutive* steps a run may lose to proxy failures (a connection
# error or an SDK ``APIError`` that is not one of the parameters the loop
# already recovers from inside ``_run_completion`` -- a rejected reasoning
# effort or ``stream_options``, both retried in place) before it gives up.
#
# A single failure does not end the run: the failed step is simply retried (the
# checkpoint still holds the state before it, exactly like the
# ``STREAM_TIMEOUT`` path), because local proxies flap -- a restart, a reload,
# a moment of full KV cache. The counter resets on any step that completes, so
# only a *consecutive* run of failures counts, and a persistently broken proxy
# ends the run after ``MAX_API_ERRORS`` steps instead of retrying every step
# of an infinite loop. Set to ``None`` to retry forever (the old behaviour).
MAX_API_ERRORS = 3

# File (relative to the working directory) that every log entry is appended
# to: session start, proxy discovery, every completion, full model reasoning
# and content, every tool call (name + full arguments) and its full result,
# per-step context usage, compaction decisions, and every exception / crash
# (with its full traceback). The log is append-only, uncapped and unrotated --
# nothing is ever truncated in it (unlike the console, which line-caps output)
# -- and it is gitignored. See ``coding_agent/logger.py``.
LOG_FILE = "log.txt"

# File (relative to the working directory) where the agent checkpoints its
# conversation state (task, current step, full message history) as JSON so an
# interrupted run can be resumed on the next start: if the file exists at
# startup, the earlier run *went wrong*, and the saved conversation is replayed
# to the model (every assistant turn, tool call and tool result, verbatim) and
# the loop restarts at the saved step -- whatever the prompt typed at that start.
# Written atomically after every assistant turn and tool result; removed when a
# run finishes so the next run starts fresh. An unusable checkpoint is moved
# aside (``session.json.corrupt-<timestamp>``) rather than deleted, so the
# evidence of what went wrong survives. Both patterns are gitignored -- they are
# transient per-session state, not a deliverable.
# See ``coding_agent/session.py``.
SESSION_FILE = "session.json"

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    timeout=TIMEOUT,
    max_retries=MAX_RETRIES,
)
