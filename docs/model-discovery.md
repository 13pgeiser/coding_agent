# Model discovery

The model the loop requests is **discovered, not hard-coded**, unless you ask
for a specific one. The **address** is discovered the same way, from the
environment: `config.py:BASE_URL` (`http://localhost:9931/v1`) is the default,
and `OPENAI_BASE_URL` -- the variable the OpenAI SDK itself reads -- overrides
it, so pointing the agent (or the compiled binary) at another engine is

```bash
OPENAI_BASE_URL=http://localhost:9932/v1 python main.py
```

with no edit and no rebuild (`config.py:_base_url_from_env` is the single place
that resolves it; an unset *or blank* variable falls back to the default).

In `config.py:MODEL`:

- `None` (the **default**) means *auto-discovery*: the loop asks the proxy which
  model(s) it exposes and uses the **first** one, so it runs against whatever
  proxy is running at `base_url` without a hardcoded name.
- A specific string asks the proxy for that model, matched first exactly, then
  case/whitespace-insensitively, then as a substring (so a nickname that differs
  from the proxy's exposed id still resolves) -- and, as a last resort, falls
  back to the first exposed model if nothing matches.

The discovery functions in `coding_agent/proxy.py` honour this: `resolve_model`
returns the configured model (or the first exposed one when `MODEL` is `None`),
and `resolve_max_context` / `supports_reasoning` / `resolve_reasoning_effort`
take the resolved model name so they all read off the *same* model. The loop
calls each once, up front, and threads the name through `_run_completion` and
compaction (so the summarization call in `coding_agent/compaction.py` uses the
resolved model too). The resolved model name is printed to the console as a
dim `[dim]Proxy[/dim]` status line up front, so you always see which model the
loop locked onto.

The **context window** is discovered from whichever field the running proxy
reports, in this order (`proxy.py:_context_window_for`): `context_window`
(OpenAI-standard), `max_model_len` (vLLM-style), `context_length` (FastFlowLM /
LM Studio / Ollama-style), llama.cpp's `meta.n_ctx`, and `meta.n_ctx_train` (the
trained window, for a server started with a smaller `--ctx-size`). Every field
is read as an attribute *or* out of the model's `model_extra`: the SDK's `Model`
schema declares only `id` / `created` / `object` / `owned_by` / `shutdown_date`,
so a proxy-specific name arrives as an extra, and reading only the attribute is
how a proxy's own field goes unseen (FastFlowLM's `context_length: 131072` used
to abort the startup with a hard `RuntimeError`). A model reporting **none** of
the five names is still a hard error -- the budget must be the proxy's real one.

**Reasoning effort** is likewise discovered, not assumed -- and it is *checked
before it is ever sent*, because a level the model's chat template rejects fails
*every* completion (i.e. the whole run). `coding_agent/proxy.py:resolve_reasoning_effort`
returns the level the loop sends, or `None` when no effort may be sent at all:

- `config.py:REASONING_EFFORT` (default `"medium"`) is only a **preference**;
- a model that advertises the efforts it accepts (a top-level
  `supports_reasoning` flag, or a list such as vLLM-style
  `capabilities.reasoning_efforts` / `supported_reasoning_efforts`) is checked
  against that list -- the preference is used when it is one of them, otherwise
  the model's **strongest advertised effort** (the last entry the proxy lists,
  skipping the `none` sentinel);
- a model that advertises no effort list but does advertise *reasoning* is still
  treated as reasoning-capable: FastFlowLM reports
  `capabilities: ["completion", "tools", "vision", "thinking"]` and
  `supported_parameters: ["tools", "tool_choice", "reasoning"]`, and neither
  spelling is an effort list, so the names in
  `proxy.py:_REASONING_CAPABILITIES` (`reasoning`, `thinking`, `think`,
  `reasoning_effort`, `chain_of_thought`) are read out of those two lists. A
  list without any of them is **not** a denial -- the loop falls through to the
  probe instead of assuming the model has no reasoning switch;
- a model that advertises **no list** is *probed* instead of being sent the
  preference blind (`proxy.py:probe_reasoning_efforts`): each candidate level is
  sent as a tiny throw-away completion (at most four) and the first one the proxy
  does not reject is used. This is the llama.cpp case -- its `/v1/models` reports
  nothing about reasoning, and its chat template raises on an unknown effort
  (`Unexpected reasoning effort medium. Supported efforts are xhigh, high, low
  and off.`), reported as a **500**, so the levels it names in that message are
  parsed and the strongest usable one is the fallback. A model that advertises
  nothing about reasoning is probed once with `low` for the same reason: a
  template that *requires* a level fails every completion when none is sent;
- anything else -- a failure unrelated to the effort (an unrelated 5xx, a
  connection reset, a timeout), or a model that rejects every probed level --
  means **no effort is sent** and the model runs with its own default reasoning.
  An unrelated failure is never read as "this level is unsupported": probing
  stops and nothing is trusted;
- when what the loop ends up sending is **not** the configured preference, the
  loop prints a `[yellow]Warning[/yellow]` line naming the configured level, the
  model and what it will use instead, and **continues** -- an unsupported effort
  is a configuration mismatch, not a reason to stop.

A proxy that only refuses the level once a *real* conversation is sent (rather
than at startup) is covered too: `_run_completion` recognises that rejection
(`proxy.is_unsupported_effort`, matching both the SDK's 4xx message and
llama.cpp's template 500), retries the same request once without the parameter,
prints the same warning, and sets `agent.last_reasoning_effort_dropped` so the
loop stops sending an effort for every remaining step.