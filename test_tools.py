"""Direct unit tests for the tool implementations in the coding_agent package.

These exercise the tool *implementations* (not the LLM loop) so they run
without needing a proxy. Run with:  ./venv/bin/python test_tools.py
"""

import os
import tempfile

from coding_agent import execute_tool

PASS = 0
FAIL = 0


def check(desc, got, expected=None, contains=None):
    global PASS, FAIL
    ok = True
    if expected is not None and got != expected:
        ok = False
    if contains is not None and contains not in got:
        ok = False
    status = "PASS" if ok else "FAIL"
    if ok:
        PASS += 1
    else:
        FAIL += 1
    print(f"[{status}] {desc}")
    if not ok:
        print(f"       got:      {got!r}")
        if expected is not None:
            print(f"       expected: {expected!r}")
        if contains is not None:
            print(f"       should contain: {contains!r}")


def main_fn():
    tmp = tempfile.mkdtemp()
    f = os.path.join(tmp, "sample.txt")
    execute_tool(
        "write_file",
        {"path": f, "content": "\n".join(f"line{i}" for i in range(1, 11)) + "\n"},
    )

    # --- read_file: whole file ---
    out = execute_tool("read_file", {"path": f})
    check("read_file whole file contains line3", out, contains="line3")
    check("read_file whole file contains line10", out, contains="line10")
    check("read_file whole file line count", out.count("\n"), 10)

    # --- read_file: ranged (1-indexed, inclusive) ---
    out = execute_tool("read_file", {"path": f, "start_line": 3, "end_line": 5})
    check("read_file lines 3-5", out, "line3\nline4\nline5\n", contains="line3")

    # --- read_file: ranged from start ---
    out = execute_tool("read_file", {"path": f, "start_line": 8})
    check("read_file from line 8", out, "line8\nline9\nline10\n")

    # --- read_file: ranged to end ---
    out = execute_tool("read_file", {"path": f, "end_line": 2})
    check("read_file up to line 2", out, "line1\nline2\n")

    # --- read_file: out of range ---
    out = execute_tool("read_file", {"path": f, "start_line": 99})
    check("read_file out of range errors", out, contains="out of range")
    out = execute_tool("read_file", {"path": f, "end_line": 99})
    check("read_file end out of range errors", out, contains="out of range")

    # --- read_file: missing file ---
    out = execute_tool("read_file", {"path": os.path.join(tmp, "nope.txt")})
    check("read_file missing file errors", out, contains="Error executing read_file")

    # --- edit_file: string replacement ---
    execute_tool("edit_file", {"path": f, "old_string": "line5", "new_string": "FIVE"})
    out = execute_tool("read_file", {"path": f, "start_line": 5, "end_line": 5})
    check("edit_file string replacement", out, "FIVE\n")

    # --- edit_file: non-unique old_string errors ---
    execute_tool("write_file", {"path": f, "content": "dup\ndup\n"})
    out = execute_tool("edit_file", {"path": f, "old_string": "dup", "new_string": "x"})
    check("edit_file non-unique errors", out, contains="unique")

    # --- edit_file: missing old_string errors ---
    out = execute_tool("edit_file", {"path": f, "old_string": "zzz", "new_string": "x"})
    check("edit_file missing string errors", out, contains="not found")

    # --- edit_file: line range replacement ---
    execute_tool("write_file", {"path": f, "content": "a\nb\nc\nd\ne\n"})
    execute_tool(
        "edit_file", {"path": f, "start_line": 2, "end_line": 3, "new_string": "B3\n"}
    )
    out = execute_tool("read_file", {"path": f})
    check("edit_file line range", out, "a\nB3\nd\ne\n")

    # --- edit_file: line range to end (trailing newline is consumed by the edit) ---
    execute_tool("edit_file", {"path": f, "start_line": 4, "new_string": "D4E"})
    out = execute_tool("read_file", {"path": f})
    check("edit_file line range to end", out, "a\nB3\nd\nD4E")

    # --- edit_file: out of range ---
    out = execute_tool("edit_file", {"path": f, "start_line": 99, "new_string": "x"})
    check("edit_file line range out of range", out, contains="out of range")

    # --- edit_file: requires new_string ---
    out = execute_tool("edit_file", {"path": f, "old_string": "a"})
    check("edit_file requires new_string", out, contains="requires new_string")

    # --- edit_file: both modes errors ---
    out = execute_tool(
        "edit_file", {"path": f, "old_string": "a", "new_string": "b", "start_line": 1}
    )
    check("edit_file both modes errors", out, contains="not both")

    # --- glob ---
    for name in [
        "keep.py",
        "drop.txt",
        "sub/one.py",
        "sub/two.py",
        "sub/nested/deep.py",
    ]:
        p = os.path.join(tmp, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write("x")
    out = execute_tool("glob", {"pattern": "**/*.py", "path": tmp})
    check(
        "glob **/*.py finds deep py",
        out,
        contains=os.path.join("sub", "nested", "deep.py"),
    )
    check("glob **/*.py matches 4 files", out.count(".py"), 4)

    # --- glob: pattern-only (cwd-relative) ---
    saved = os.getcwd()
    try:
        os.chdir(tmp)
        out = execute_tool("glob", {"pattern": "*.py"})
        check("glob cwd-relative *.py", out, contains="keep.py")
        out2 = execute_tool("glob", {"pattern": "**/*.py"})
        check("glob cwd '**/*.py'", out2, contains="deep.py")
    finally:
        os.chdir(saved)

    # --- glob: no matches ---
    out = execute_tool("glob", {"pattern": "**/*.md", "path": tmp})
    check("glob no matches", out, contains="No files matched")

    # --- glob: absolute pattern used as-is ---
    out = execute_tool("glob", {"pattern": tmp + "/*.py"})
    check("glob absolute pattern", out, contains="keep.py")

    # --- list_dir ---
    out = execute_tool("list_dir", {"path": tmp})
    check("list_dir marks sub as dir", out, contains="dir: sub")
    check("list_dir marks keep.py as file", out, contains="file: keep.py")

    # --- list_dir: cwd default ---
    saved = os.getcwd()
    try:
        os.chdir(tmp)
        out = execute_tool("list_dir", {})
        check("list_dir cwd default", out, contains="dir: sub")
    finally:
        os.chdir(saved)

    print(f"\n{PASS} passed, {FAIL} failed")
    return FAIL == 0


if __name__ == "__main__":
    import sys

    sys.exit(0 if main_fn() else 1)
