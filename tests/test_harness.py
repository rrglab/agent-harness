import unittest
from agent_harness import Claim, Objective, Observation, Outcome, run


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.goal = Objective("actual outcome", ("one", "two"))

    def worker(self, attempt):
        self.assertEqual(attempt.objective, self.goal)
        return Claim(True, "claimed complete")

    def test_claim_cannot_end_loop(self):
        result = run(self.goal, self.worker, lambda g: (), max_attempts=2)
        self.assertEqual(result.outcome, Outcome.EXHAUSTED)
        self.assertEqual(result.attempts, 2)

    def test_fresh_observations_drive_continuation(self):
        calls = []
        def worker(attempt):
            calls.append(attempt)
            return Claim(True, "done")
        def verifier(goal):
            return (Observation("one", True, "readback"),
                    Observation("two", len(calls) > 1, "readback"))
        result = run(self.goal, worker, verifier)
        self.assertEqual(result.outcome, Outcome.VERIFIED)
        self.assertEqual(result.attempts, 2)
        self.assertFalse(calls[1].previous_observations[1].passed)
        self.assertIs(calls[1].objective, self.goal)

    def test_missing_criterion_not_verified(self):
        result = run(self.goal, self.worker, lambda g: (Observation("one", True, "x"),))
        self.assertEqual(result.outcome, Outcome.EXHAUSTED)

    def test_duplicate_criterion_blocked(self):
        result = run(self.goal, self.worker, lambda g: (Observation("one", True, "x"),
                                                        Observation("one", True, "y")))
        self.assertEqual(result.outcome, Outcome.BLOCKED)

    def test_unknown_criterion_blocked(self):
        result = run(self.goal, self.worker, lambda g: (Observation("other", True, "x"),))
        self.assertEqual(result.outcome, Outcome.BLOCKED)

    def test_invalid_reference_blocked(self):
        result = run(self.goal, self.worker, lambda g: (Observation("one", True, ""),))
        self.assertEqual(result.outcome, Outcome.BLOCKED)

    def test_truthy_nonboolean_blocked(self):
        result = run(self.goal, self.worker, lambda g: (Observation("one", "yes", "x"),))
        self.assertEqual(result.outcome, Outcome.BLOCKED)

    def test_no_stale_pass(self):
        count = 0
        def verifier(goal):
            nonlocal count
            count += 1
            return (Observation("one" if count == 1 else "two", True, "x"),)
        self.assertEqual(run(self.goal, self.worker, verifier, max_attempts=2).outcome,
                         Outcome.EXHAUSTED)

    def test_verifier_failure_blocked(self):
        def broken(goal):
            raise RuntimeError("synthetic")
        self.assertEqual(run(self.goal, self.worker, broken).reason, "VERIFIER_ERROR")

    def test_worker_failure_blocked(self):
        def broken(attempt):
            raise RuntimeError("synthetic")
        self.assertEqual(run(self.goal, broken, lambda g: ()).reason, "WORKER_ERROR")

    def test_invalid_objectives_and_budgets(self):
        for criteria in [(), ("one", "one"), ("",)]:
            with self.assertRaises(ValueError):
                Objective("goal", criteria)
        for budget in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                run(self.goal, self.worker, lambda g: (), max_attempts=budget)

    def test_resume_after_three_attempts_preserves_objective_and_evidence(self):
        calls = []
        def worker(attempt):
            calls.append(attempt)
            return Claim(True, "claimed")
        def verify(goal):
            return tuple(Observation(c, len(calls) >= 5, "readback") for c in goal.criteria)
        first = run(self.goal, worker, verify)
        self.assertEqual(first.outcome, Outcome.EXHAUSTED)
        final = run(self.goal, worker, verify, resume=first)
        self.assertEqual(final.outcome, Outcome.VERIFIED)
        self.assertEqual(final.attempts, 5)
        self.assertEqual(calls[3].previous_observations, first.observations)
        self.assertEqual([a.number for a in calls], [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            run(Objective("different", ("one",)), worker, verify, resume=first)
        with self.assertRaises(ValueError):
            run(self.goal, worker, verify, resume=final)

    def test_explicit_attempt_budget_above_old_cap(self):
        result = run(self.goal, self.worker, lambda g: (), max_attempts=1001)
        self.assertEqual(result.attempts, 1001)
        self.assertEqual(result.outcome, Outcome.EXHAUSTED)

    def test_worker_cannot_be_same_callback(self):
        callback = self.worker
        with self.assertRaises(ValueError):
            run(self.goal, callback, callback)

    def test_verified_result_not_dependent_on_worker_claim(self):
        result = run(self.goal, lambda a: Claim(False, "not sure"),
                     lambda g: tuple(Observation(c, True, "x") for c in g.criteria))
        self.assertEqual(result.outcome, Outcome.VERIFIED)
        self.assertFalse(result.claimed_complete)
