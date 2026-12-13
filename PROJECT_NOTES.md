# Default-run results and interpretation

These results are generated from the default synthetic configuration (`seed=20261213`). They are reproducible outputs of the included simulator, not empirical market evidence. Re-run the project to regenerate the tables and charts.

## Default configuration

- 13 equal-length intervals per session.
- 35 training days.
- 15 normal test days.
- 15 volume-regime-shift stress days.
- 100,000 mean daily market-volume units.
- 5,000 parent-order units.
- 10% maximum participation per interval.
- Volume-profile stress changes the intraday shape only; price volatility and spread assumptions remain unchanged.

## Summary

| Scenario | Strategy | Mean profile WAPE | Mean fill rate | Mean shortfall | Mean unfilled quantity |
|---|---|---:|---:|---:|---:|
| Normal test | TWAP | 25.71% | 100.00% | 2.69 bps | 0.00 |
| Normal test | Forecast-driven VWAP | 25.71% | 100.00% | 2.67 bps | 0.00 |
| Volume-regime shift | TWAP | 42.77% | 100.00% | 2.03 bps | 0.00 |
| Volume-regime shift | Forecast-driven VWAP | 42.77% | 99.08% | 2.13 bps | 46.22 |

The table is rounded. The project output CSV files contain the full-precision values. These values correspond to version 1.0.0 of the prototype and its default configuration. If the results change after a code or dependency update, regenerate and update this note rather than treating the values above as fixed targets.

## What the simulation illustrates

1. The historical profile forecast is less representative after the deliberately introduced volume-profile shift.
2. Under the configured participation cap, TWAP completes the parent order in the stress sample, while the forecast-driven VWAP-style schedule leaves a small average residual quantity.
3. Mean shortfall differences are small in this particular simulation. Forecast-driven VWAP-style execution has slightly lower mean shortfall in the normal test sample and slightly higher mean shortfall in the regime-shift sample. No general conclusion about the relative merits of TWAP and VWAP should be drawn.
4. The result depends on the specified synthetic data-generating process, order size, participation constraint, and stylised cost function.

## Questions for further investigation

- Why does the forecast-driven strategy leave a residual in the shifted-volume scenario?
- How sensitive are the results to the participation cap and parent-order size?
- How does the result change with a different training window?
- Does an exponentially weighted profile adapt more quickly after a regime change?
- What happens when spreads and volatility deteriorate at the same time as volume shape changes?
- How would a causal intraday capacity estimate differ from the ex-post interval-volume proxy used here?
