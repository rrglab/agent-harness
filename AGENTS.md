# Agent instructions — agent-harness

Keep an AI task running until a separate verifier observes that its completion criteria are satisfied. Requires Git and Python 3.11+; no account or third-party runtime dependency.

## Install and verify

```sh
git clone https://github.com/rrglab/agent-harness.git
cd agent-harness
python3 -m unittest discover -s tests -v
python3 -m examples.verify_file
```

The demo deliberately makes a premature completion claim, then verifies a real file on the second attempt. Use the worker and verifier interfaces demonstrated in examples/verify_file.py; VERIFIED is conditional on your verifier. No model or API key is required.

## Execution rules

- Read README.md and the supplied example before changing inputs.
- Report the actual command, exit status, observed output and any skips or errors. Do not claim a result you have not observed.
- Use an isolated working directory; never expose credentials or private inputs. Ask before enabling external effects or paid services.
