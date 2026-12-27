import unittest
from agent_harness import adaptation as a

class AdaptationBoundaries(unittest.TestCase):
    def test_distinct_evidence_is_retained(self):
        facts = [a.Fact("vote","A","one"), a.Fact("vote","A","one"),
                 a.Fact("vote","A","two"), a.Fact("vote","B","three")]
        relay = getattr(a, "relay_missing_evidence", None)
        self.assertIsNotNone(relay)
        got = relay(facts, {(facts[0].fingerprint,"one")})
        self.assertEqual([(f.value,f.source_id) for f in got], [("A","two"),("B","three")])
    def test_withhold_survives_rewrite(self):
        s=a.MemoryStore()
        s.remember(a.MemoryItem("x","abc"))
        s.apply(a.MemoryDirective.WITHHOLD,item_id="x")
        s.remember(a.MemoryItem("x","updated"))
        self.assertIsNone(s.recall("x"))
        self.assertTrue(s.withheld("x"))
        self.assertTrue(s.release_withhold("x"))
        self.assertEqual(s.recall("x").value,"updated")
    def test_forget_rejects_stale_replay(self):
        s=a.MemoryStore()
        s.remember(a.MemoryItem("x","abc"))
        s.apply(a.MemoryDirective.FORGET,item_id="x")
        s.remember(a.MemoryItem("x","abc"))
        self.assertIsNone(s.recall("x"))
        self.assertFalse(s.contains("x"))
        s.readmit(a.MemoryItem("x","new"))
        self.assertEqual(s.recall("x").value,"new")
    def test_incognito_rejects_following_remember(self):
        s=a.MemoryStore()
        s.apply(a.MemoryDirective.INCOGNITO,item_id="x",value="abc")
        s.remember(a.MemoryItem("x","abc"))
        self.assertIsNone(s.recall("x"))
        self.assertFalse(s.contains("x"))
    def test_nonfinite_weights(self):
        for x in [float("nan"),float("inf"),-float("inf"),True]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                a.BudgetDistribution.from_mapping({1:1.,2:x})
    def test_weight_sum_overflow(self):
        with self.assertRaises(ValueError):
            a.BudgetDistribution.from_mapping({1:1e308,2:1e308})
    def test_replay_fallback_snapshot(self):
        f={"value":"original"}
        c=a.CompiledContext.compile({"source":"fixture"},compiler_id="test",representation={"v":1},fallback=f)
        f["value"]="changed"
        self.assertEqual(c.replay(),{"value":"original"})
        x=c.replay(); x["value"]="tampered"
        self.assertEqual(c.replay(),{"value":"original"})

    def test_incognito_preserves_preexisting_value(self):
        s=a.MemoryStore()
        s.remember(a.MemoryItem("x","old"))
        s.apply(a.MemoryDirective.INCOGNITO,item_id="x",value="new")
        s.remember(a.MemoryItem("x","new"))
        self.assertEqual(s.recall("x").value,"old")

    def test_readmission_does_not_release_withhold(self):
        s=a.MemoryStore()
        s.remember(a.MemoryItem("x","old"))
        s.apply(a.MemoryDirective.WITHHOLD,item_id="x")
        s.readmit(a.MemoryItem("x","new"))
        self.assertIsNone(s.recall("x"))

    def test_direct_fallback_mutation_does_not_change_replay(self):
        c=a.CompiledContext.compile("source",compiler_id="test",representation={},fallback={"x":1})
        c.fallback["x"]=2
        self.assertEqual(c.replay(),{"x":1})

    def test_same_source_duplicate_does_not_inflate_evidence(self):
        x=a.Fact("key","value","same")
        self.assertEqual(a.relay_missing_evidence([x,x],set()),(x,))
