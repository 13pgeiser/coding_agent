# The release build: one binary, easy to deploy

`make release` compiles the agent into **one executable**, `dist/coding-agent`,
with [Nuitka](https://nuitka.net). The CPython interpreter, the `coding_agent`
package, the OpenAI SDK, tiktoken (BPE data file included) and rich are all
packed into that single file, so deploying the agent is copying that one file to
a machine that has neither Python nor this repository -- no venv, no
`pip install`, no `main.py`, no `requirements.txt`.

```bash
make release          # a few minutes; needs a C compiler and `patchelf`
./dist/coding-agent   # run it from the directory the agent should work in
```

The binary behaves exactly like `make run`: the prompt is typed interactively
(`cli.DEFAULT_PROMPT` is `None`), and `log.txt`, `session.json` and `handover.md`
are resolved against the *current working directory*, so run it from the tree you
want it to work on. Its proxy settings come from `coding_agent/config.py`, which
is compiled into it -- rebuild to change them.

It is large (about 160 MB) because a whole Python environment is inside it; it
starts in well under a second.

## Why the recipe looks like that

Everything that is not obvious lives in the `Makefile` comments too; this is the
reasoning behind them.

- **`--mode=onefile`** is what makes it a single file. On Linux it needs
  `patchelf` to rewrite the executable's RPATH: `requirements-dev.txt` pins the
  pip `patchelf` package and the recipe puts the venv's `bin` first on `PATH`, so
  a machine with no system `patchelf` can still build.
- **`--python-flag=no_site`** keeps the site-packages of whatever Python the
  target machine happens to have out of the binary's import path -- a deployed
  binary must not depend on what it was built next to.
- **`--main=main.py`** (rather than a positional argument) makes Nuitka compile
  the entry point as an ordinary module instead of `__main__`. That is what lets
  `main.py` notice it is running inside a binary and act as an interpreter
  (`coding-agent -c '...'`, `coding-agent script.py`) instead of restarting the
  agent on every invocation -- and it is how `tests/test_binary.py` inspects a
  build. `--no-deployment-flag=self-execution` keeps Nuitka from refusing those
  invocations first.
- **`--include-package=...` lists every dependency the agent reaches
  *dynamically*, and this part is not optional:
  - the **OpenAI SDK** resolves `client.chat.completions` through a lazy
    `__getattr__` (`openai/resources/chat/__init__.py` calls
    `importlib.import_module("openai.resources.chat.chat")`), so no static import
    of that submodule exists anywhere in the code. Without naming the package the
    binary builds, starts, prints its startup banner -- and then dies on the
    *first completion* with `ModuleNotFoundError: No module named
    'openai.resources.chat.chat'`, the failure mode that is hardest to spot
    because everything before the first proxy call looks fine.
  - **tiktoken** loads its BPE file at *runtime* (Nuitka's package configuration
    downloads `o200k_base.tiktoken` into the build) and discovers the
    encoding-to-plugin mapping through the `tiktoken_ext` registry, so `tiktoken`
    *and* `tiktoken_ext` are named.
  - `rich`, `pydantic`, `pydantic_core`, `typing_inspection`, `certifi`, `anyio`,
    `sniffio`, `httpcore2`, `httpx2`, `h11`, `idna`, `urllib3`, `requests`,
    `truststore` and `coding_agent` itself are the rest of the import graph,
    listed so it is all compiled rather than left to import-time discovery.
- **Nuitka's build tree is deleted afterwards** (`dist/main.build`,
  `dist/main.onefile-build` -- a few hundred MB of C sources and objects), so
  `dist/` holds the artifact and nothing else. `dist/` and `build/` are
  gitignored, and `make mrproper` removes them along with the venv.

## What the binary is expected to do

`tests/test_binary.py` checks the artifact instead of trusting the recipe. It
starts the binary from a temporary directory (no venv, no `PYTHONPATH`, no
`main.py` in sight) and verifies that:

- it refuses an empty prompt (the entry point is in there);
- `coding-agent -c ...` runs, and the compiled `coding_agent` package can be
  imported and count tokens (so tiktoken's data file is really inside);
- the whole agent runs against an OpenAI-compatible proxy -- discovery, the loop,
  the console, the checkpoint, the log;
- a checkpoint left behind by a run whose proxy was unreachable is *resumed*: the
  saved turns are replayed and the run is finished.

Those tests **skip themselves** until `dist/coding-agent` exists, so `make check`
stays a fast run that needs no toolchain; `make release` is the step that produces
the thing they test.

The proxy they talk to is the one on `config.BASE_URL` (`http://localhost:9931/v1`
by default) -- the binary's address is a compile-time constant, so nothing inside
it is patched. When nothing listens there the tests stand a minimal
OpenAI-compatible stub up on that port themselves; when something already does (a
development box, where the agent really runs), they use the real proxy, since a
stub cannot be made to write the checkpoint the resume test needs.
