"""The prompt text the loop starts (and hands over) its conversation with.

:data:`SYSTEM_PROMPT` lives in its own module -- rather than in
:mod:`coding_agent.agent` -- for one reason: a session checkpoint is replayed
under the system prompt the run is *currently* configured with (see
:func:`coding_agent.session.resume_state`), and the resume logic must be able to
read that prompt without importing the agent loop it belongs to. ``agent.py``
re-exports it, so ``from coding_agent.agent import SYSTEM_PROMPT`` keeps working.

:func:`handover_prompt` is the same idea for the *handover* a run leaves behind
when it runs low on steps (see ``config.py:STEP_WARN_FRACTION``): it builds the
user turn that carries the previous run's notes to the next one, and it lives
here so the wording is testable and next to the other prompt text instead of
buried in the loop. :data:`PROMPT_HEADER` is the same idea for the *interactive
prompt*: the header ``cli.resolve_prompt`` prints before reading lines from the
terminal, kept here so all prompt text lives in one module.
:data:`COMMAND_HELP` documents the interactive commands (``/exit``,
``/compact``, ``/resume``) the prompt header prints before the operator types.
"""

__all__ = [
    "COMMAND_HELP",
    "HANDOVER_HEADER",
    "INIT_PROMPT",
    "PROMPT_HEADER",
    "SYSTEM_PROMPT",
    "handover_prompt",
]

# The header printed before reading the prompt interactively (see
# ``coding_agent.cli.read_interactive_prompt``): it tells the operator the
# "empty line submits" protocol before they type anything.
PROMPT_HEADER = (
    "Type the prompt (one or more lines); press Enter on an empty line "
    "to submit it, or press Ctrl-D at an empty prompt."
)

# The commands the interactive prompt understands. They are typed *instead of* a
# prompt (before the first line, at the ``Prompt>`` prompt -- see
# ``coding_agent.cli.parse_command``): ``/exit`` quits without running,
# ``/compact`` forces a compaction of the resumed conversation, and ``/resume``
# replays ``session.json``.
COMMAND_HELP = (
    "Commands: /exit quits, /init creates/updates AGENTS.md, /compact forces "
    "compaction, /resume replays session.json."
)

# The task the ``/init`` command runs (see ``coding_agent.cli.parse_command``):
# the agent creates or updates ``AGENTS.md`` from the repository's source code.
INIT_PROMPT = """Create or update `AGENTS.md` for this repository.

Prefer source code as truth over docs.

Good `AGENTS.md` content is hard-earned context that took reading
multiple files to infer.

Include only high-signal, repo-specific guidance such as:
- exact commands and shortcuts the agent would otherwise guess wrong
- architecture notes that are not obvious from filenames
- conventions that differ from language or framework defaults
- setup requirements, environment quirks, and operational gotchas
- references to existing instruction sources that matter

Exclude:
- generic software advice
- long tutorials or exhaustive file trees
- obvious language conventions
- speculative claims or anything you could not verify"""

# The one-line framing the loop puts in front of a handover when it delivers it
# to the model: a bare pile of notes would read like a fresh instruction, and
# the model needs to know it is continuing someone else's run.
HANDOVER_HEADER = (
    "The previous run of this task ran low on steps and handed its work over. "
    "Its notes are below; the conversation it was working from has been "
    "replayed to you, so you are continuing that run, not starting over."
)

SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Use the provided tools to write, "
    "test, and debug code until the user's task is fully verified.\n\n"
    "The supported tools are:\n"
    "- run_shell: Execute a shell command (e.g., run python scripts, pytest, ls, git) (bash, 120s timeout).\n"
    "- write_file: Write or overwrite a file with given content. Creates parent directories if needed.\n"
    "- read_file: Read the contents of a file, optionally a 1-indexed start_line..end_line range.\n"
    "- edit_file: Replace the first occurrence of old_string with new_string, or replace a 1-indexed start_line..end_line range with new_string. Provide either the string pair or the line range, not both.\n"
    "- glob: Find files matching a glob pattern, optionally under a path.\n"
    "- list_dir: List the entries in a directory, marking each as a directory or a file.\n"
    "- append_file: Append content to a file, creating it if it does not exist. Does not modify existing content.\n"
    "- multi_edit: Apply multiple unique old_string -> new_string replacements to a single file in one call.\n"
    "- grep: Search file contents for a regex pattern, returning 'path:line:content' for each match.\n"
    "- delete_file: Delete a file.\n"
    "- apply_patch: Apply a unified-diff patch to a file.\n"
)


def handover_prompt(notes: str, *, step: int | None = None) -> str:
    """Return the user turn that carries a previous run's handover notes.

    ``notes`` is the handover text (:class:`coding_agent.agent.StepBudget`
    renders it; ``agent.read_handover`` reads it back). ``step`` is the step the
    previous run stopped on, added to the framing when the caller knows it --
    the notes themselves already carry the accounting, so the turn stays a
    short "here is where the work stopped" message either way.
    """
    text = notes.strip() or "(the previous run left no notes)"
    head = HANDOVER_HEADER
    if step is not None:
        head = f"{HANDOVER_HEADER} It stopped after step {step}."
    return f"{head}\n\n{text}"
