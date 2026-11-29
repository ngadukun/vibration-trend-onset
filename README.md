# Vibration Trend Classification and Onset Estimation

[![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ngadukun/vibration-trend-onset/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ngadukun/vibration-trend-onset/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A stdlib-only Python 3.13 entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty ($20 in USDC). It reads an irregularly sampled vibration series, identifies its underlying trend, and estimates the start of any lasting or temporary change.

## Contract

For every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) — a UTF-8 JSON line holding equal-length `timestamps` and `values` arrays — the program writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`): one JSON line with exactly the keys `label` and `onset_time`. For a change, `onset_time` is a finite number inside the input time range; otherwise it is `null`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## How it works

Everything is computed in log10 space (amplitudes are positive and the noise is multiplicative), with robust statistics (medians, MAD) throughout:

1. **Floor split.** Low inactive readings sit far below the active level; they are split off at the lowest wide gap in the sorted log-values. Two guards keep genuine regimes intact: a low group that is simply an earlier long regime, and a low group that wraps one solid high block at a modest ratio (a baseline with a spike), are both treated as active.
2. **Insufficient-data rules.** Fewer than 15 active readings (rule A) or an active span under 14 days (rule B) answer `insufficient_data` at once.
3. **Glitch filter.** A centred 5-reading median filter marks isolated sensor glitches; they still count as active timestamps but not toward levels.
4. **Change-point search.** A winsorized CUSUM-style split scan finds the dominant upward shift. Shape tests on the post segment separate a spike (peak, then recovery toward the old baseline) from a step (flat new plateau) and a sustained rise (level still growing in the last third). A rolling-median spike scan covers excursions the single split dilutes. Brief excursions that start at their peak and decay — restart transients — are masked and the search repeats.
5. **Confirmation and onset.** A change is confirmed only with the brief's support: at least 6 active readings spanning at least 10 days strictly before onset, and at least 7 spanning at least 14 days at or after it. Onset is estimated with a forward-window crossing (midpoint between the bracketing readings), refined for rises by walking back to the last baseline contact. An unconfirmable departure confined to the last 2–5 active readings is rule C: `insufficient_data`.

The program is deterministic: two runs on the same case write identical bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

No dependencies beyond the Python 3.13 standard library, no network.

## License

MIT — see `LICENSE`.
