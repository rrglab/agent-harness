"""Small model-neutral execution loop with a separately supplied verifier."""
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class Outcome(str, Enum):
    VERIFIED = "VERIFIED"
    EXHAUSTED = "EXHAUSTED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class Objective:
    name: str
    criteria: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("objective name required")
        if (not isinstance(self.criteria, tuple) or not self.criteria
                or any(not isinstance(c, str) or not c.strip() for c in self.criteria)
                or len(set(self.criteria)) != len(self.criteria)):
            raise ValueError("criteria must be nonempty and unique")


@dataclass(frozen=True)
class Observation:
    criterion: str
    passed: bool
    reference: str


@dataclass(frozen=True)
class Attempt:
    number: int
    objective: Objective
    previous_observations: tuple[Observation, ...]


@dataclass(frozen=True)
class Claim:
    completed: bool
    summary: str


@dataclass(frozen=True)
class Receipt:
    objective: Objective
    outcome: Outcome
    attempts: int
    claimed_complete: bool
    observations: tuple[Observation, ...]
    reason: str


Worker = Callable[[Attempt], Claim]
Verifier = Callable[[Objective], tuple[Observation, ...]]


def run(objective: Objective, worker: Worker, verifier: Verifier,
        *, max_attempts: int = 3) -> Receipt:
    """Stop only after all criteria pass a fresh, operator-selected check.

    The verifier reads actual outcomes independently of the worker claim.
    This library does not authenticate callbacks, enforce time/cost limits,
    sandbox code or guarantee verifier independence.
    """
    if type(max_attempts) is not int or not 1 <= max_attempts <= 1000:
        raise ValueError("max_attempts must be an integer between 1 and 1000")
    if worker is verifier:
        raise ValueError("worker and verifier must be separate callbacks")
    if not isinstance(objective, Objective):
        raise TypeError("objective required")
    observations: tuple[Observation, ...] = ()
    claimed = False
    for number in range(1, max_attempts + 1):
        try:
            claim = worker(Attempt(number, objective, observations))
            if not isinstance(claim, Claim) or type(claim.completed) is not bool:
                raise ValueError("INVALID_WORKER_CLAIM")
            claimed = claim.completed
        except Exception:
            return Receipt(objective, Outcome.BLOCKED, number, False, (), "WORKER_ERROR")
        try:
            checked = verifier(objective)
            if not isinstance(checked, tuple):
                raise ValueError("INVALID_CHECK")
            seen = set()
            for item in checked:
                if (not isinstance(item, Observation)
                        or item.criterion not in objective.criteria
                        or item.criterion in seen
                        or type(item.passed) is not bool
                        or not isinstance(item.reference, str)
                        or not item.reference.strip()):
                    raise ValueError("INVALID_OBSERVATION")
                seen.add(item.criterion)
            observations = checked
        except Exception:
            return Receipt(objective, Outcome.BLOCKED, number, claimed, (), "VERIFIER_ERROR")
        if (len(observations) == len(objective.criteria)
                and all(item.passed for item in observations)):
            return Receipt(objective, Outcome.VERIFIED, number, claimed, observations,
                           "ALL_CRITERIA_VERIFIED")
    return Receipt(objective, Outcome.EXHAUSTED, max_attempts, claimed, observations,
                   "ATTEMPT_LIMIT")
