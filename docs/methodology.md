# Methodology and model specification

## 1. Purpose

This document describes the simplified quantitative methods used in the synthetic algorithmic-execution research prototype. It is intended to make assumptions and calculations transparent and reproducible.

## 2. Data-generating process

A session consists of $T$ equal-length intervals. The default configuration uses $T=13$.

### 2.1 Intraday volume profile

The baseline profile is a normalised U-shaped vector:

$$
b_t = \frac{0.55 + 0.75x_t^2}{\sum_{j=1}^{T}(0.55+0.75x_j^2)},
\qquad x_t\in[-1,1].
$$

For each simulated day, realised interval shares are drawn as:

$$
(s_{d,1},\ldots,s_{d,T})\sim\mathrm{Dirichlet}(\kappa b_1,\ldots,\kappa b_T),
$$

where $\kappa$ controls concentration around the baseline profile. Daily total volume is lognormally distributed, with its arithmetic mean set to the configured daily-volume mean. Interval volume is the product of daily total volume and realised interval share.

The stress profile is a convex combination of the baseline profile and a normalised Gaussian-shaped peak around the middle of the session. It is a controlled regime-shift scenario, not an empirical market regime.

### 2.2 Price and spread process

The mid-price follows an uncalibrated lognormal random walk:

$$
P_t^{mid}=P_0\exp\left(\sum_{j=1}^{t}\epsilon_j\right),
\qquad \epsilon_j\sim N(0,\sigma^2).
$$

Spreads are generated from a lognormal distribution around a configured positive mean. Neither process is calibrated to an instrument, venue, or historical dataset.

## 3. Volume-profile forecast

For training day $d$, the realised intraday share is:

$$
s_{d,t}=\frac{V_{d,t}}{\sum_{j=1}^{T}V_{d,j}}.
$$

The forecast share for interval $t$ is the equally weighted average across $D$ training days:

$$
\widehat{s}_t=\frac{1}{D}\sum_{d=1}^{D}s_{d,t}.
$$

The forecast is a distribution over intervals and sums to one. It does not forecast total daily volume.

### 3.1 Profile WAPE

For a test day with realised total volume $V_d=\sum_t V_{d,t}$, the forecast shares are scaled by the realised total solely for profile-shape evaluation:

$$
\mathrm{WAPE}_{\mathrm{profile}}=100\times
\frac{\sum_t|V_{d,t}-\widehat{s}_tV_d|}{V_d}.
$$

This diagnostic isolates intraday shape error. It benefits from knowledge of the realised daily total and must not be interpreted as a deployable forecast of total or interval volume.

## 4. Execution scheduling

Let $Q$ be the parent order and $T$ the number of intervals.

### 4.1 TWAP

$$
q_t^{\mathrm{TWAP}}=Q/T.
$$

### 4.2 Forecast-driven VWAP-style schedule

$$
q_t^{\mathrm{VWAP}}=Q\widehat{s}_t.
$$

The simulator uses cumulative target quantities. In interval $t$, the desired quantity is the cumulative target less the quantity already executed. Executed quantity is capped by both the remaining parent order and a maximum participation rate multiplied by that interval's realised market volume:

$$
q_{t}^{\mathrm{exec}} = \min\left[\max\left(0,Q\sum_{j=1}^{t}w_j  -   \sum_{j=1}^{t-1}q_{j}^{\mathrm{exec}}    \right),    \rho V_t,    Q-\sum_{j=1}^{t-1}q_{j}^{\mathrm{exec}}\right].
$$

Here $w_t$ is either the TWAP or forecast-driven weight and $\rho$ is the maximum participation parameter.

**Important timing limitation:** the capacity $\rho V_t$ uses full-interval realised volume. It is an ex-post proxy and would not be available to a live algorithm at the start of the interval. This prototype therefore does not model a truly causal intraday participation-control process.

## 5. Execution cost

For the simulated buy order, execution price is:

$$
P_t^{exec}=P_t^{mid}\left(1+\frac{S_t/2+\eta\sqrt{q_t^{exec}/V_t}}{10,000}\right),
$$

where $S_t$ is the interval spread in basis points and $\eta$ is a stylised temporary-impact coefficient in basis points.

This impact function is a simplifying assumption, not an empirical model. It is not calibrated, and impact is not fed back into subsequent simulated market prices.

## 6. Implementation shortfall

Let $P_0$ be the decision/arrival price, $Q$ the parent quantity, and $Q_u$ the unfilled residual. The simplified implementation shortfall for a buy order is:

$$
IS_{bps}=10,000\times
\frac{\sum_tq_t^{exec}(P_t^{exec}-P_0)+Q_u(P_T^{mid}-P_0)}{QP_0}.
$$

The unfilled quantity is marked against the final interval mid-price. A positive value indicates an execution cost relative to the arrival price under this convention; a negative value can occur if prices move favourably.

## 7. Evaluation design

- Training sample: baseline volume profile.
- Normal test sample: independent draws from the baseline profile.
- Stress sample: independent draws from the shifted profile.
- The same trained profile is used for both test scenarios.
- Both TWAP and forecast-driven VWAP-style schedules are evaluated on each test day.
- Price volatility and spread assumptions are held constant in the volume-shift stress scenario to isolate the profile-shape change.

## 8. Interpretation

The project is designed to illustrate model-risk questions, not to establish a preferred execution strategy. Results depend on synthetic parameter choices, the interval discretisation, the ex-post capacity proxy, the simplified impact function, and the selected stress scenario. They should not be generalised to live trading.
