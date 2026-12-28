# Forecast Audit Agent — traced with Sentry

A small Python agent that audits three simulated forecasting bots
(stocks / perps / prediction markets): what each bot sealed, total notional
exposure, leaderboard standing, and anything inconsistent. Every run is
instrumented with **Sentry Agent Tracing** manual spans
(`gen_ai.invoke_agent` → `gen_ai.chat` / `gen_ai.execute_tool`), following
Sentry's GenAI span conventions with `sentry-sdk` 3.1.0.

The debugging story: in `--mode v1` the tools return full sealed-order JSON
(receipt, signature, internal ids and all), and every result stays in the
conversation history, re-sent on each subsequent model call. In `--mode v2`
the tools return compact summaries. Same question, same model, same tools:

| Metric | v1 (verbose tools) | v2 (compact tools) |
| --- | ---: | ---: |
| Model / tool calls | 7 / 6 | 7 / 6 |
| Input tokens | 11,215 | 4,985 (**−55.5%**) |
| Output tokens | 1,380 | 984 |
| Tool-result bytes | 6,239 | 2,641 (**−57.7%**) |
| Wall time | 14.24 s | 13.68 s |
| Parse / tool errors | 0 / 0 | 0 / 0 |

The audit also caught a real bug: all three bots had sealed the identical
order (buy 0.0001 BTC-USD @ limit 1, `asset_class: "crypto"`) — including the
"stocks" and "predictions" bots — and none appeared in the returned
leaderboard top 500.

## Run it

```bash
pip install -r requirements.txt

export SENTRY_DSN="..."        # your Sentry project DSN (free plan is fine)
export MODEL_BASE_URL="https://your-openai-compatible-endpoint/v1"
export MODEL_API_KEY="..."     # key for that endpoint
export MODEL_NAME="deepseek-v4.1-flash"   # or any chat model
export MODEL_PROVIDER="deepseek"

python forecast_audit_agent.py --mode v1
python forecast_audit_agent.py --mode v2
python verify.py 'out/spans-*.jsonl'
```

No model handy? `python forecast_audit_agent.py --mode v2 --mock-model`
runs a deterministic scripted stand-in offline (token counts are estimates
and marked as such — do not present mock traces as real ones).

By default the agent reads the sanitized files in `sample-data/`
(structure mirrors the real sealed orders; ids and signatures are redacted
placeholders). Point `--data-dir` at your own directory containing
`PREDICTED-stocks.json`, `PREDICTED-perps.json`,
`PREDICTED-predictions.json`, and `leaderboard-2026-12-27.json` to audit
real data.

Each run writes `out/run-<mode>-<timestamp>.json` (totals, tool log, final
report) and mirrors every span to `out/spans-<mode>-<timestamp>.jsonl`.
`verify.py` asserts the span shape (one root, sibling chat/tool spans, token
attributes present) without a Sentry account. With `SENTRY_DSN` set, the
same spans go to Sentry as two comparable conversations,
`forecast-audit-v1` and `forecast-audit-v2`.

Secrets come from environment variables only and are never printed or
written to disk by the agent.
