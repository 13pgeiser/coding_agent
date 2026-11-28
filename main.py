from coding_agent import run_agent

if __name__ == "__main__":
    prompt = "Create a python script `fib.py` with a fibonacci function, write a unit test `test_fib.py`, and run pytest to verify it works."
    run_agent(prompt)
