"""The live ``Thinking`` panel: the model's reasoning shown as it streams.

The panel is rendered as its own titled box (never inline) so the model's
thoughts stay visually distinct from any tool-output panel that follows.

Rich's ``Live`` display crops its renderable once it outgrows the console,
which made the Thinking panel freeze mid-sentence the moment the reasoning
reached the console height. This module replaces that behaviour with a
*scrolling* panel: the renderable clips itself to the console height and
offsets the body so the **tail** stays visible, so long reasoning scrolls off
the top like ``tail -f`` while it keeps streaming. The border and title stay
in place and are never scrolled away.

:func:`thinking_panel` returns the renderable for a reasoning snapshot and
console; the agent wraps it in a ``rich`` ``Live`` display (see
``coding_agent.agent._run_completion``).
"""

from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.measure import Measurement
from rich.panel import Panel
from rich.text import Text


class ScrollingPanel:
    """A ``Thinking`` panel whose content scrolls once it outgrows the console.

    The panel's *body* lines are rendered first, then clipped to the available
    console height with a tail offset, so the most recent lines remain visible
    while older ones scroll off the top. The border and title are drawn around
    the clipped body and are never scrolled away.

    A negative ``scroll_offset`` means "follow the tail" (the default): the
    offset is derived from the rendered height at draw time, so the newest
    lines are always shown. A non-negative offset is honoured verbatim -- used
    by the tests to pin a specific scroll position.
    """

    def __init__(self, reasoning: str, scroll_offset: int = -1) -> None:
        self.reasoning = reasoning
        self.scroll_offset = scroll_offset

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        # Body height available: console height minus the panel's top and
        # bottom borders and its title line. A console too small to fit any
        # body simply yields an empty one.
        height = console.size.height
        body_height = height - 3 if height > 3 else 0

        # Render the reasoning as plain lines (no padding, wrapping only
        # beyond the console width) so the windowing below is line-exact.
        body = list(
            console.render_lines(
                self.reasoning,
                options.update(height=None, width=options.max_width),
                pad=False,
            )
        )

        offset = self.scroll_offset
        if offset < 0:
            # Follow the tail: keep the *last* ``body_height`` lines.
            offset = max(0, len(body) - body_height)
        window = body[offset : offset + body_height]

        body_text = _window_text(window)

        panel = Panel(
            body_text,
            title="[b]Thinking[/b]",
            title_align="left",
            style="bold blue",
        )
        yield from panel.__rich_console__(
            console, options.update(height=None, width=options.max_width)
        )

    def __rich_measure__(
        self, console: Console, options: ConsoleOptions
    ) -> Measurement:
        panel = Panel(
            self.reasoning,
            title="[b]Thinking[/b]",
            title_align="left",
            style="bold blue",
        )
        return panel.__rich_measure__(console, options)


def _window_text(window) -> Text:
    """Join rendered body lines back into a plain ``Text`` for the panel body.

    The segments of each rendered line are concatenated (their text only --
    styling is re-applied by the panel's own rendering), with the lines joined
    by newlines, so the windowed content can be handed to ``Panel`` as an
    ordinary renderable.
    """
    body_text = Text()
    for index, line in enumerate(window):
        if index:
            body_text.append("\n")
        for segment in line:
            body_text.append(segment.text)
    return body_text


def thinking_panel(reasoning: str, console: Console | None = None) -> RenderableType:
    """Return the ``Thinking`` renderable for ``reasoning`` on ``console``.

    When ``console`` is given and tall enough to scroll meaningfully, a
    :class:`ScrollingPanel` is returned (tail-following, so the newest
    reasoning is always visible). Otherwise -- no console, or a console too
    small to fit a border, a title and one body line -- the plain,
    non-scrolling :class:`rich.panel.Panel` is returned instead.
    """
    if console is None or console.size.height <= 3:
        return Panel(
            reasoning,
            title="[b]Thinking[/b]",
            title_align="left",
            style="bold blue",
        )
    return ScrollingPanel(reasoning)
