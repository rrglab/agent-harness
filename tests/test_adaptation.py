import unittest

from agent_harness.adaptation import (
    BudgetDistribution,
    CompiledContext,
    Fact,
    MemoryDirective,
    MemoryItem,
    MemoryStore,
    RuntimeController,
    independent_source_count,
    relay_missing_facts,
)


class AdaptationTests(unittest.TestCase):
    def test_echo_relay_deduplicates_and_preserves_source_count(self):
        facts = (
            Fact("answer", 42, "source-a"),
            Fact("answer", 42, "source-b"),
            Fact("other", "x", "source-c"),
        )
        out = relay_missing_facts(facts, {facts[0].fingerprint})
        self.assertEqual([fact.key for fact in out], ["other"])
        self.assertEqual(independent_source_count(facts), 3)
        self.assertEqual(independent_source_count(out), 1)

    def test_memory_directives_are_distinct(self):
        store = MemoryStore()
        item = MemoryItem("allergy", "peanuts")
        store.remember(item)
        self.assertFalse(store.apply(MemoryDirective.INCOGNITO,
                                     item_id="secret", value="never store"))
        self.assertFalse(store.contains("secret"))
        self.assertTrue(store.apply(MemoryDirective.WITHHOLD, item_id="allergy"))
        self.assertIsNone(store.recall("allergy"))
        self.assertTrue(store.contains("allergy"))
        self.assertTrue(store.apply(MemoryDirective.FORGET, item_id="allergy"))
        self.assertFalse(store.contains("allergy"))
        self.assertFalse(store.withheld("allergy"))

    def test_runtime_controller_is_boundary_local(self):
        controller = RuntimeController(
            "retry-on-transient", "tool_result",
            lambda signals: signals.get("retryable") is True, "retry",
        )
        self.assertIsNone(controller.decide("before_tool", {"retryable": True}))
        decision = controller.decide("tool_result", {"retryable": True})
        self.assertEqual(decision.action, "retry")
        self.assertEqual(decision.controller_id, "retry-on-transient")

    def test_budget_distribution_optimizes_expected_operating_point(self):
        distribution = BudgetDistribution.from_mapping({1: 1.0, 8: 3.0})
        self.assertEqual(distribution.normalized, ((1, 0.25), (8, 0.75)))
        self.assertAlmostEqual(
            distribution.expected_success({1: 0.4, 8: 0.8}), 0.7,
        )

    def test_compiled_context_is_provenance_bound_and_replayable(self):
        source = {"skill": "verification", "version": 1}
        context = CompiledContext.compile(
            source,
            compiler_id="test-compiler-v1",
            representation={"opaque": [1, 2]},
            fallback="skill:verification:v1",
        )
        self.assertTrue(context.matches(source))
        self.assertFalse(context.matches({"skill": "verification", "version": 2}))
        self.assertEqual(context.replay(), "skill:verification:v1")
        self.assertTrue(context.experimental)

    def test_invalid_budget_distribution_rejected(self):
        with self.assertRaises(ValueError):
            BudgetDistribution.from_mapping({1: 0.0})
        with self.assertRaises(ValueError):
            BudgetDistribution(((1, 1.0), (1, 2.0)))

    def test_controller_rejects_non_mapping_signals(self):
        controller = RuntimeController("c", "b", lambda _: True, "a")
        with self.assertRaises(TypeError):
            controller.decide("b", [])
