"""Reproduce a false completion claim followed by an actual verified result."""
from pathlib import Path
from tempfile import TemporaryDirectory
from agent_harness import Claim, Objective, Observation, run


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.txt"
        objective = Objective("write exact result", ("artifact_matches",))

        def worker(attempt):
            if attempt.number == 2:
                path.write_text("correct\n", encoding="utf-8")
            return Claim(True, "done")

        def verifier(goal):
            valid = path.is_file() and path.read_text(encoding="utf-8") == "correct\n"
            return (Observation(goal.criteria[0], valid, "local artifact readback"),)

        receipt = run(objective, worker, verifier, max_attempts=3)
        print(receipt.outcome.value, "attempts=", receipt.attempts)
        assert receipt.attempts == 2 and receipt.outcome.value == "VERIFIED"


if __name__ == "__main__":
    main()
