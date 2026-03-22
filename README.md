# finbench-tooling

Batch task generation scripts + dev guide for [QFBench](https://github.com/QF-Bench/QuantitativeFinance-Bench).

## Contents

| File | Purpose |
|------|---------|
| `FINBENCH_DEV_GUIDE.md` | **Main dev guide** — task structure, oracle verification, calibration standards, common pitfalls |
| `gen-12-tasks.py` | Generate 12 diverse tasks across pricing/risk/strategy |
| `gen-pricing-tasks.py` | Pricing domain tasks (options, bonds, derivatives) |
| `gen-risk-tasks.py` | Risk domain tasks (VaR, CVaR, greeks, stress) |
| `gen-strategy-tasks.py` | Strategy domain tasks (momentum, stat arb, backtest) |
| `gen-hard-tasks.py` | Hard-tier tasks targeting low agent pass rate |
| `gen-all-remaining.py` | Batch-generate all remaining planned tasks |

## Quick Start

```bash
# Generate tasks into ./new-tasks/
python3 gen-pricing-tasks.py --output ./new-tasks

# Then deploy to server & verify oracle
scp -i ~/.ssh/openclaw_key -r ./new-tasks root@159.65.5.105:/tmp/
ssh -i ~/.ssh/openclaw_key root@159.65.5.105 \
  'cp -r /tmp/new-tasks/* /root/finance-bench/tasks/'

# On server: run oracle
cd /root/finance-bench
CLAUDE_CODE_OAUTH_TOKEN=... harbor run -p tasks/ -t TASK_NAME -a oracle -n 1 -q --force-build
```

See `FINBENCH_DEV_GUIDE.md` for the full workflow.
