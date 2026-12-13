# Prototype validation and test matrix

This matrix records what the current prototype checks and what remains outside its scope. It is not a regulatory compliance matrix.

| Area | Current check or diagnostic | Limitation / future work |
|---|---|---|
| Configuration | Rejects invalid dimensions, non-positive quantities, and invalid participation/volatility/spread parameters | Does not validate all possible real-world parameter constraints |
| Synthetic data | Reproducible generation; positive volume, prices and spreads; daily shares sum to one | Data are synthetic and not empirically calibrated |
| Volume forecast | Historical average daily share profile; profile WAPE on test days | No challenger model, uncertainty interval, total-volume forecast, or online update |
| Time split | Training data are generated separately from normal and stress test samples | No rolling-origin evaluation or model-selection protocol |
| Execution schedule | Target weights sum to one; parent-order accounting; interval participation cap | Uses ex-post full-interval volume as capacity |
| Execution prices | Buy price includes half-spread and stylised temporary impact | No order-book, queue, venue, latency, permanent-impact, or adverse-selection model |
| Backtesting | Day-level TWAP and VWAP-style metrics across normal and shifted-profile samples | Small synthetic sample and simplified cost model |
| Stress testing | Intraday volume profile changes from training regime | No joint stress to volatility, spreads, market depth, data, venue or operational systems |
| Controls | Participation constraint is tested in code | No price collar, order-size control, stale-data fallback, or functioning kill-switch model in this version |
| Monitoring | Forecast error, fill rate, shortfall and participation are recorded | No alert thresholds, escalation process, or ongoing live monitoring |
| Reproducibility | Fixed seed, CLI, persisted outputs, automated unit/smoke tests | Results are reproducible only for a fixed software environment and configuration |

## Automated tests

The test suite checks:

- valid and invalid project configurations;
- normalisation and reproducibility of synthetic profiles/data;
- estimator output and WAPE behaviour;
- participation constraints and parent-order accounting;
- rejection of malformed inputs;
- deterministic pipeline outputs and generation of expected artefacts.

## Out-of-scope validation questions

A production validation would require evidence and testing not available in this educational simulation, including actual model documentation and code, representative order/trade/market data, real-time data availability, venue and instrument coverage, execution-system integration, realistic matching and queue mechanics, independent market-impact calibration, and evidence of the design and operating effectiveness of the full control framework.
