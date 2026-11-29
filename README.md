# Vibration Trend Classification and Onset Estimation

Entry for make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
("Vibration Trend Classification and Onset Estimation", $20, winner only,
deadline 6 Dec 2026 21:00 WIB).

`main.py` (Python 3.13 stdlib only) reads an irregularly sampled vibration
series (`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` and writes
`{"label", "onset_time"}` to `MAKEFUN_OUTPUT_DIR`.

Method: split off low floor readings (largest log-gap in the lower half of
sorted values); rolling 75th-percentile smoother (window 7) tracks the upper
operating level so recurring low levels do not fake a departure; rules A/B
(<15 active readings / <14-day active span -> insufficient_data); first
decisive departure judged against the local pre-level (75th pct of previous
20 smoothed readings), onset = midpoint of the bracketing readings; rule C
(tail-only departure, 2-5 elevated readings, <7 days -> insufficient_data);
spike vs step vs sustained rise from late level, post-onset peak and time
to reach 90% of the late level. Deterministic, no network, no randomness.

Dev phase: 7/8 public examples pass the reference checker (dev-1,2,3,5,6,7,8).
Known miss: dev-4 (a small +27% step whose plateau barely clears the local
pre-step level) is called no_change.
