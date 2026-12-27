# Agent Harness

## Start here

Keep an AI task running until a separate verifier observes that its completion criteria are satisfied. Requires Git and Python 3.11+; no account or third-party runtime dependency.

```sh
git clone https://github.com/rrglab/agent-harness.git
cd agent-harness
python3 -m unittest discover -s tests -v
python3 -m examples.verify_file
```

The demo deliberately makes a premature completion claim, then verifies a real file on the second attempt. Use the worker and verifier interfaces demonstrated in examples/verify_file.py; VERIFIED is conditional on your verifier. No model or API key is required.

A small, model-neutral execution loop for keeping an objective active until a separately supplied verifier observes that all completion criteria are satisfied.

Requires Python 3.11+. No third-party runtime dependencies, provider accounts, credentials, automatic network requests, or installation steps.

## Optional FastAPI MCP port

The package can expose explicitly classified Python functions through FastAPI's MCP endpoint without changing the dependency-free core:

```sh
python3 -m pip install -e ".[mcp]"
```

```python
from agent_harness.mcp import MCPTool, build_mcp_app

app = build_mcp_app(
    [
        MCPTool(
            "inspect_state",
            inspect_state,
            "Inspect current observed state.",
            side_effect=False,
        ),
        MCPTool(
            "execute_action",
            execute_action,
            "Execute an action after mandate validation.",
            side_effect=True,
        ),
    ],
    auth=fastmcp_auth_provider,
)
```

The MCP layer is transport and discovery only. Side-effecting tools require a FastMCP authentication provider because FastAPI route dependencies do not automatically protect MCP tools. Mandate checks, authorization scope, revocation, execution and independent verification remain in the application's control plane. Read-only tools can be used without an auth provider for local testing.

## Evidence-bound completion claims

A final agent report is a claim, not evidence. Use `agent_harness.evidence` to validate the minimum artefacts behind common claims before a separate verifier decides whether the objective is VERIFIED:

```python
from agent_harness.evidence import Evidence, assess_claim

assessment = assess_claim(
    "bug_fixed",
    (
        Evidence(
            "reproduction",
            "ci://run/123",
            command="python3 -m unittest tests.test_regression",
            output="before: FAIL; after: PASS",
            exit_code=0,
            baseline_status="failed",
            current_status="passed",
            written_before_fix=True,
        ),
    ),
)
assert assessment.supported
```

The validator requires exact commands, runner output and exit status where applicable; it rejects a self-written post-fix test as the only support and requires a complete suite for a no-regressions claim. It reports missing evidence, not dishonesty. It does not replace independent verification or attest that a log is genuine.

## Execution contract

Supply an immutable objective and its criteria, a worker callback, a separate verifier callback, and a maximum number of attempts. The worker may claim completion, but its claim cannot terminate the loop. The verifier checks actual outcomes and returns criterion-level observations and references. Every attempt receives the same objective and the previous check results.

The example deliberately claims completion before the expected file exists. The loop continues and stops only after a successful readback on the second attempt.

Outcomes: VERIFIED (all current criteria passed), EXHAUSTED (attempt limit), BLOCKED (callback failure or invalid observation). Missing evidence never becomes verified, and observations from different attempts are not combined.

## Scope

This is a reusable execution primitive, not a full autonomous agent platform. The caller must supply trusted worker and verifier implementations, establish genuine verifier independence, and enforce authorization, resource limits, persistence, process isolation and external effects outside this library. The attempt limit is not a time, token or financial budget. VERIFIED is conditional on the supplied verifier and does not constitute independent attestation or proof of business value.

### Evidence-bound reflection

An optional `reflector(attempt, claim, observations)` callback can turn a failed verification into a proposed correction for the next attempt. Only the latest reflection is passed to the worker; exhausted receipts preserve it for resume. A successful check never invokes the reflector. Reflections are untrusted advice, not evidence, permission or verification. The caller controls model choice, sensitive inputs, persistence and resource budgets. A reflector error returns BLOCKED rather than inventing a lesson.

Inspired by Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning* (NeurIPS 2023), https://arxiv.org/abs/2303.11366. This is an independent implementation of the feedback pattern, not a claim of benchmark replication or proven learning improvement.

## Licensing (prospective)

[RSAL 1.0](LICENSE): up to two commercial human users free; from the third a commercial license is required for RSAL-covered material. AI agents do not count. Prior Apache-2.0 grants and third-party terms remain valid. [Paid subscriptions](https://github.com/rrglab/rrglab/blob/main/COMMERCIAL-SUBSCRIPTION-POLICY.txt).
