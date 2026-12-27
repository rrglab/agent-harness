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
    previous_reflection: str | None = None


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
    reflection: str | None = None


Worker = Callable[[Attempt], Claim]
Verifier = Callable[[Objective], tuple[Observation, ...]]
Reflector = Callable[[Attempt, Claim, tuple[Observation, ...]], str]


def run(objective: Objective, worker: Worker, verifier: Verifier,
        *, max_attempts: int = 3, resume: Receipt | None = None,
        reflector: Reflector | None = None) -> Receipt:
    """Stop only after all criteria pass a fresh, operator-selected check.

    The attempt budget applies to this invocation, not the objective lifetime.
    An EXHAUSTED receipt can be supplied to resume the same objective.
    The verifier reads actual outcomes independently of the worker claim.
    This library does not authenticate callbacks, enforce time/cost limits,
    sandbox code or guarantee verifier independence.
    """
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    if worker is verifier:
        raise ValueError("worker and verifier must be separate callbacks")
    if not isinstance(objective, Objective):
        raise TypeError("objective required")
    observations: tuple[Observation, ...] = ()
    claimed = False
    reflection: str | None = None
    completed_attempts = 0
    if resume is not None:
        if (not isinstance(resume, Receipt) or resume.objective != objective
                or resume.outcome is not Outcome.EXHAUSTED
                or type(resume.attempts) is not int or resume.attempts < 1):
            raise ValueError("resume requires an exhausted receipt for the same objective")
        completed_attempts = resume.attempts
        observations = resume.observations
        claimed = resume.claimed_complete
        reflection = resume.reflection
    for number in range(completed_attempts + 1, completed_attempts + max_attempts + 1):
        try:
            attempt = Attempt(number, objective, observations, reflection)
            claim = worker(attempt)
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
        if reflector is not None:
            try:
                reflection = reflector(attempt, claim, observations)
                if not isinstance(reflection, str) or not reflection.strip():
                    raise ValueError("INVALID_REFLECTION")
            except Exception:
                return Receipt(objective, Outcome.BLOCKED, number, claimed, observations,
                               "REFLECTOR_ERROR")
        else:
            reflection = None
    return Receipt(objective, Outcome.EXHAUSTED, completed_attempts + max_attempts, claimed, observations,
                   "ATTEMPT_LIMIT", reflection)


from .evidence import Evidence, EvidenceAssessment, assess_claim
