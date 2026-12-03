# Agent Harness

A small, model-neutral execution loop for keeping an objective active until a separately supplied verifier observes that all completion criteria are satisfied.

```sh
python3 -m unittest discover -s tests -v
python3 -m examples.verify_file
```

Requires Python 3.11+. No third-party dependencies, provider accounts, credentials, automatic network requests, or installation steps.

## Execution contract

Supply an immutable objective and its criteria, a worker callback, a separate verifier callback, and a maximum number of attempts. The worker may claim completion, but its claim cannot terminate the loop. The verifier checks actual outcomes and returns criterion-level observations and references. Every attempt receives the same objective and the previous check results.

The example deliberately claims completion before the expected file exists. The loop continues and stops only after a successful readback on the second attempt.

Outcomes: VERIFIED (all current criteria passed), EXHAUSTED (attempt limit), BLOCKED (callback failure or invalid observation). Missing evidence never becomes verified, and observations from different attempts are not combined.

## Scope

This is a reusable execution primitive, not a full autonomous agent platform. The caller must supply trusted worker and verifier implementations, establish genuine verifier independence, and enforce authorization, resource limits, persistence, process isolation and external effects outside this library. The attempt limit is not a time, token or financial budget. VERIFIED is conditional on the supplied verifier and does not constitute independent attestation or proof of business value.

Original public reference implementation from REHT Research Group. Apache-2.0.
