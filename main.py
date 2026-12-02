import sys

from coding_agent.agent import run_agent
from coding_agent.interactive import run_interactive

DEMO_TASK = "Create a python script `fib.py` with a fibonacci function, write a unit test `test_fib.py`, and run pytest to verify it works."


def run_demo() -> None:
    """Run the fixed fib task once, fresh, and exit (no session file left behind)."""
    run_agent(DEMO_TASK)  # session_path defaults to None -> nothing persisted


def main() -> None:
    if "--demo" in sys.argv[1:]:
        run_demo()
        return
    # Interactive: resumes any existing session before prompting (resume-always).
    run_interactive()


if __name__ == "__main__":
    main()
