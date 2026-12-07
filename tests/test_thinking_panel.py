"""Tests for the scrolling ``Thinking`` panel (``coding_agent.thinking_panel``).

The panel's job: show the model's reasoning live, and once it outgrows the
console, *scroll* (keep the tail visible) instead of freezing -- the bug this
module was written to fix.
"""

from rich.console import Console

from coding_agent.thinking_panel import ScrollingPanel, thinking_panel


def _render(renderable, width=40, height=8):
    """Render ``renderable`` on a console of the given size; return its text."""
    console = Console(width=width, height=height, force_terminal=True)
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()


def _console():
    """A fixed-size terminal console (80x24 defaults overridden per test)."""
    return Console(width=40, height=8, force_terminal=True)


def _lines(rendered):
    """The visible body lines of a rendered panel (border lines stripped)."""
    import re

    text = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    return [
        line.strip("│ ")
        for line in text.splitlines()
        if line.strip().startswith("│") and line.strip("│ ")
    ]


def test_short_reasoning_renders_like_a_plain_panel():
    """Short reasoning fits: every line is visible, no scrolling involved."""
    panel = thinking_panel(
        "alpha\nbeta\n", Console(width=40, height=10, force_terminal=True)
    )
    body = _lines(_render(panel))
    assert body == ["alpha", "beta"]


def test_long_reasoning_keeps_the_tail_visible():
    """The regression test: reasoning taller than the console scrolls, so the
    *last* lines are visible (a frozen/cropped panel would show the first)."""
    reasoning = "".join(f"line {i}\n" for i in range(60))
    body = _lines(_render(thinking_panel(reasoning, _console())))
    assert "line 59" in body  # the newest line is visible
    assert "line 0" not in body  # the oldest has scrolled off
    # Console height 8 -> title + 2 borders + 5 body lines; the last one is
    # empty (the trailing newline) and filtered out of ``body``.
    assert len(body) == 4


def test_scroll_offset_pins_the_position():
    """A non-negative ``scroll_offset`` is honoured verbatim (test hook)."""
    reasoning = "".join(f"line {i}\n" for i in range(60))
    body = _lines(_render(ScrollingPanel(reasoning, scroll_offset=10)))
    assert body[0] == "line 10"


def test_growing_reasoning_keeps_scrolling():
    """As more reasoning streams in, the window keeps following the tail."""
    for count in (3, 10, 60):
        reasoning = "".join(f"line {i}\n" for i in range(count))
        body = _lines(_render(thinking_panel(reasoning, _console())))
        assert body[-1] == f"line {count - 1}"


def test_tiny_console_falls_back_to_plain_panel():
    """A console too small to scroll (height <= 3) gets the plain panel."""
    from rich.panel import Panel

    reasoning = "alpha\nbeta\ngamma\n"
    panel = thinking_panel(reasoning, Console(width=40, height=2, force_terminal=True))
    assert isinstance(panel, Panel)
    # ... and so does "no console" at all (e.g. a non-terminal console).
    assert isinstance(thinking_panel(reasoning, None), Panel)


def test_scroll_offset_negative_follows_tail():
    """The default offset (-1) means follow-the-tail, not a literal offset."""
    reasoning = "".join(f"line {i}\n" for i in range(60))
    default = _render(ScrollingPanel(reasoning), 40, 8)
    # Tail-following keeps the last 5 body lines: lines 56..59 plus the empty
    # line its trailing newline starts.
    explicit = _render(ScrollingPanel(reasoning, scroll_offset=56), 40, 8)
    assert default == explicit
