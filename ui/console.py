"""Console creation, glyph detection, and lightweight multiline input helpers."""
from __future__ import annotations

import io
import sys
from typing import TextIO

from rich.console import Console

from ui.theme import VELDRA_THEME, get_glyphs


def supports_unicode(stream: TextIO | None = None, *, force_ascii: bool = False) -> bool:
    """Return True when the target stream safely supports Unicode box/status glyphs."""
    if force_ascii:
        return False
    target = stream if stream is not None else sys.stdout
    enc = getattr(target, "encoding", None) or ""
    return "utf" in enc.lower()


def create_console(
    *,
    file: TextIO | None = None,
    record: bool = False,
    width: int | None = None,
    no_color: bool | None = None,
) -> Console:
    """Create a themed Rich Console using the Veldra palette."""
    kwargs: dict = {
        "theme": VELDRA_THEME,
        "record": record,
        "soft_wrap": False,
        "highlight": False,
    }
    if file is not None:
        kwargs["file"] = file
    if width is not None:
        kwargs["width"] = width
    if no_color is not None:
        kwargs["no_color"] = no_color
    return Console(**kwargs)


def read_user_message(console: Console, *, unicode_supported: bool = True) -> str:
    """Read a single-line or multiline message using standard `input()`.

    Multiline modes (zero extra dependencies, stays compatible with `builtins.input` tests):
      - Wrap text in triple quotes: start with ``\"\"\"`` and end with a line containing ``\"\"\"``
      - Line continuation: end any line with ``\\``
    """
    g = get_glyphs(unicode_supported=unicode_supported)
    console.print(f"[user]You {g.prompt}[/user] ", end="")
    first = input("")
    if not sys.stdin.isatty():
        console.print()

    stripped = first.strip()
    if stripped.startswith('"""'):
        body_start = stripped[3:]
        if body_start.endswith('"""') and len(body_start) >= 3:
            return body_start[:-3].strip()
        lines = [body_start] if body_start else []
        while True:
            console.print("[muted]...[/muted] ", end="")
            nxt = input("")
            if nxt.strip().endswith('"""'):
                tail = nxt.strip()[:-3]
                if tail:
                    lines.append(tail)
                break
            lines.append(nxt)
        return "\n".join(lines).strip()

    if first.endswith("\\"):
        lines = [first[:-1]]
        while True:
            console.print("[muted]...[/muted] ", end="")
            nxt = input("")
            if nxt.endswith("\\"):
                lines.append(nxt[:-1])
                continue
            lines.append(nxt)
            break
        return "\n".join(lines).strip()

    return stripped


def capture_renderable(renderable: object, *, width: int = 100) -> str:
    """Render any Rich object to plain text (used by unit tests)."""
    buf = io.StringIO()
    con = create_console(file=buf, record=True, width=width, no_color=True)
    con.print(renderable)
    return buf.getvalue()
