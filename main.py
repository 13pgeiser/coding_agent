import os

from coding_agent import resume_session, run_agent
from coding_agent.config import SESSION_PATH

DEMO_TASK = "Create a python script `fib.py` with a fibonacci function, write a unit test `test_fib.py`, and run pytest to verify it works."


def main() -> None:
    if SESSION_PATH and os.path.exists(SESSION_PATH):
        # An interrupted run (or one that hit the step cap) can be continued.
        resume_session(SESSION_PATH)
        return
    run_agent(DEMO_TASK, session_path=SESSION_PATH)


if __name__ == "__main__":
    main()
