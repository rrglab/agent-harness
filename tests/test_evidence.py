import unittest

from agent_harness.evidence import Evidence, assess_claim


class EvidenceTests(unittest.TestCase):
    def test_test_claim_requires_command_output_and_success(self):
        evidence = (
            Evidence(
                "test",
                "run-1",
                command="python3 -m unittest discover -s tests -v",
                output="Ran 8 tests ... OK",
                exit_code=0,
            ),
        )
        self.assertTrue(assess_claim("tests_pass", evidence).supported)

    def test_summary_without_runner_output_is_not_evidence(self):
        evidence = (Evidence("test", "report-1", output="all tests pass"),)
        result = assess_claim("tests_pass", evidence)
        self.assertFalse(result.supported)
        self.assertIn("test command", result.missing[0])

    def test_self_written_tests_do_not_stand_alone(self):
        evidence = (
            Evidence(
                "test",
                "agent-test",
                command="python3 -m unittest tests.test_new",
                output="OK",
                exit_code=0,
                self_written=True,
            ),
        )
        self.assertFalse(assess_claim("tests_pass", evidence).supported)

    def test_bug_fix_requires_before_and_after_states(self):
        evidence = (
            Evidence(
                "reproduction",
                "repro-1",
                command="python3 -m unittest tests.test_regression",
                output="before: FAIL; after: PASS",
                exit_code=0,
                baseline_status="failed",
                current_status="passed",
                written_before_fix=True,
            ),
        )
        self.assertTrue(assess_claim("bug_fixed", evidence).supported)

    def test_diff_build_and_full_suite_rules(self):
        self.assertTrue(
            assess_claim(
                "files_changed",
                (
                    Evidence(
                        "diff",
                        "diff-1",
                        command="git diff --stat",
                        output="2 files changed",
                        exit_code=0,
                    ),
                ),
            ).supported
        )
        self.assertTrue(
            assess_claim(
                "build_succeeded",
                (
                    Evidence(
                        "build",
                        "build-1",
                        command="python3 -m compileall agent_harness",
                        output="compile ok",
                        exit_code=0,
                    ),
                ),
            ).supported
        )
        self.assertTrue(
            assess_claim(
                "no_regressions",
                (
                    Evidence(
                        "suite",
                        "suite-1",
                        command="python3 -m unittest discover -s tests -v",
                        output="Ran 13 tests ... OK",
                        exit_code=0,
                        full_suite=True,
                    ),
                ),
            ).supported
        )


if __name__ == "__main__":
    unittest.main()
