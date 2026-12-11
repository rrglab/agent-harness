import unittest
from agent_harness import Claim, Objective, Observation, Outcome, run


class ReflectionTests(unittest.TestCase):
    def test_verified_failure_drives_next_attempt(self):
        goal = Objective("deliver", ("exists",))
        attempts = []
        reflected = []

        def worker(attempt):
            attempts.append(attempt)
            return Claim(True, "unverified claim")

        def verifier(objective):
            return (Observation("exists", len(attempts) > 1, "readback"),)

        def reflector(attempt, claim, observations):
            reflected.append(observations)
            self.assertFalse(observations[0].passed)
            return "Check destination before claiming completion."

        result = run(goal, worker, verifier, reflector=reflector)
        self.assertEqual(result.outcome, Outcome.VERIFIED)
        self.assertIsNone(attempts[0].previous_reflection)
        self.assertEqual(attempts[1].previous_reflection,
                         "Check destination before claiming completion.")
        self.assertEqual(len(reflected), 1)
        self.assertEqual(attempts[1].objective, goal)

    def test_reflection_cannot_verify_and_is_retained_on_resume(self):
        goal = Objective("deliver", ("exists",))
        seen = []
        def worker(attempt):
            seen.append(attempt)
            return Claim(True, "done")
        def verifier(objective):
            return (Observation("exists", False, "missing"),)
        first = run(goal, worker, verifier, max_attempts=1,
                    reflector=lambda *args: "Everything is complete.")
        self.assertEqual(first.outcome, Outcome.EXHAUSTED)
        second = run(goal, worker, verifier, max_attempts=1, resume=first)
        self.assertEqual(seen[-1].previous_reflection, first.reflection)
        self.assertEqual(second.outcome, Outcome.EXHAUSTED)

    def test_reflector_failure_cannot_create_success(self):
        goal = Objective("deliver", ("exists",))
        result = run(goal, lambda a: Claim(True, "done"), lambda g: (),
                     reflector=lambda *args: "")
        self.assertEqual(result.reason, "REFLECTOR_ERROR")
        self.assertEqual(result.outcome, Outcome.BLOCKED)

    def test_no_reflection_on_invalid_verifier(self):
        goal = Objective("deliver", ("exists",))
        calls = []
        result = run(goal, lambda a: Claim(True, "done"),
                     lambda g: (Observation("unknown", True, "x"),),
                     reflector=lambda *args: calls.append(args))
        self.assertEqual(result.reason, "VERIFIER_ERROR")
        self.assertEqual(calls, [])
