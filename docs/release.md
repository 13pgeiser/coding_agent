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
- **`--nofollow-import-to=...` keeps the *test code of those dependencies* out.**
  `--include-package` is blunt: it takes every submodule of a package, and
  several of these distributions ship their test suite inside it, so the build
  used to reach `pytest` or `unittest` -- which is what Nuitka's anti-bloat
  plugin reports (`https://nuitka.net/info/unwanted-module.html`):

      anti-bloat: Undesirable import of 'pytest' in 'sniffio._tests.test_sniffio'

  A test framework gets compiled into the artifact only to produce that warning,
  and the build is slower for files that never run. Nuitka's own package
  configuration already drops `regex`'s and `certifi`'s tests; the recipe names
  the ones it does not know about:

  | excluded | what it is |
  | --- | --- |
  | `anyio.pytest_plugin` | anyio's pytest plugin -- importable only under pytest |
  | `sniffio._tests` | sniffio's test suite, shipped as `sniffio/_tests/` |
  | `*.tests` | the convention Nuitka documents for "a package's tests" |

  A pattern matches a module **and everything below it**
  (`ModuleName.matchesToShellPattern`), so naming the test *package* is what
  excludes the test *modules* -- that is exactly what `--include-package`'s own
  help suggests (`To avoid unwanted sub packages, e.g. tests you can e.g. do this
  "--nofollow-import-to=*.tests"`). Nuitka says so when it honours it, which is
  also how the effect is verified:

      Nuitka-Inclusion:WARNING: Not allowed to include module 'sniffio._tests'
      due to 'Module is exact match of 'sniffio._tests' instructed by user to
      not follow to using '--nofollow-import-to'.'.

  The warning is answered by *excluding* the tests, never by muting it:
  `--noinclude-pytest-mode=allow` or `--nowarn-mnemonic=unwanted-module` would
  make the message disappear while still compiling pytest, which is the opposite
  of what the warning is for (and `tests/test_binary.py` asserts neither is used).
- **`--user-package-configuration-file=nuitka-package.config.yml`** writes the same
  exclusion the way Nuitka writes it for the packages it knows. Nuitka ships no
  configuration for `sniffio` (it covers `regex`, `certifi` and dozens of others),
  and `sniffio` keeps its tests under `_tests`, so no pattern of the form
  `*.tests` reaches them; the file holds the `anti-bloat` / `no-auto-follow` rule
  for `sniffio._tests`, which is the entry a contribution to Nuitka would add.
  Both the option and the rule are kept deliberately: they are independent guards
  on one rule, the option being the one whose effect Nuitka prints back.

  The `# checksum:` on the `- module-name:` line is Nuitka's guard against a stale
  rule -- a user configuration is *merged* into what Nuitka already knows about the
  module, and the checksum says what it was merged from. Editing the rule without
  updating it makes Nuitka say
  `Detected 1 module(s) with mismatching checksum in 'nuitka-package.config.yml'`
  and validate the file's schema instead of using it;
  `tests/test_binary.py` runs Nuitka's own
  `nuitka.format.YamlChecker.checkOrUpdateChecksum` on a copy to keep the two in
  step.
- **Nuitka's build tree is deleted afterwards** (`dist/main.build`,
  `dist/main.onefile-build` -- a few hundred MB of C sources and objects), so
  `dist/` holds the artifact and nothing else. `dist/` and `build/` are
  gitignored, and `make mrproper` removes them along with the venv.

## What the binary is expected to do

`tests/test_binary.py` checks the artifact instead of trusting the recipe. It
starts the binary from a temporary directory (no venv, no `PYTHONPATH`, no
`main.py` in sight) and verifies that:

- it refuses an empty prompt (the entry point is in there);
- `coding-agent -c ...` runs the snippet instead of the agent, and the compiled
  `coding_agent` package can be imported from it and count tokens (so tiktoken's
  data file is really inside). That first half is what caught `cli.is_binary()`
  being wrong (`__name__ == "__main__"`, which is never true for a module that is
  imported rather than run), so the binary had been handing `-c` back to the agent
  all along; see *Structure* in `AGENTS.md`;
- the whole agent runs against an OpenAI-compatible proxy -- discovery, the loop,
  the console, the checkpoint, the log;
- a checkpoint left behind by a run whose proxy was unreachable is *resumed*: the
  saved turns are replayed and the run is finished.

Those tests **skip themselves** until `dist/coding-agent` exists, so `make check`
stays a fast run that needs no toolchain; `make release` is the step that produces
the thing they test.

The same file also checks the *recipe* itself, which needs no binary: that the
`--nofollow-import-to` exclusions above are still there, that the recipe points
Nuitka at `nuitka-package.config.yml` and that the file holds the `sniffio` rule
with a checksum Nuitka accepts for it, and that no option mutes the anti-bloat
warning instead of fixing it.

One trap worth knowing about: the binary's prompt is typed interactively, so
`_run` in that file feeds it an **empty** prompt unless a test says otherwise. A
test that forgot to would otherwise start a full agent run against whatever proxy
happens to be listening on `config.BASE_URL`.

The proxy they talk to is the one on `config.BASE_URL` (`http://localhost:9931/v1`
by default, unless the build-time environment set `OPENAI_BASE_URL`) -- the
binary's address is a compile-time constant, but it reads `OPENAI_BASE_URL` at
import like any other process, so a deployment can be re-pointed at another
engine without rebuilding. When nothing listens there the tests stand a minimal
OpenAI-compatible stub up on that port themselves; when something already does (a
development box, where the agent really runs), they use the real proxy, since a
stub cannot be made to write the checkpoint the resume test needs.
