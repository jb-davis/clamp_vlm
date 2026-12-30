# clamp-vlm

Odometry-clamped cubic B-spline trajectory planning with 2B-class VLMs on TartanDrive 2.0.

## Overview

`clamp-vlm` evaluates off-the-shelf 2B-class vision-language models on off-road driving from 2-frame wide-aspect RGB inputs (`t - 0.5s`, `t`, resized to `672x364`) and live ego velocity by outputting 6 fixed-width unsigned offset integers representing the 3 free control knots `[C2, C3, C4]` of an odometry-clamped open uniform cubic B-spline (`T=64` steps at 10 Hz = `6.4 s` horizon).

## Codec

- Longitudinal `x`: `x_int = clip(200 + round(5 * x_m), 0, 999)` (`0.2 m` step, `[-40.0 m, +159.8 m]`)
- Lateral `y`: `y_int = clip(500 + round(10 * y_m), 0, 999)` (`0.1 m` step, `[-50.0 m, +49.9 m]`)
- Format: `"XXX YYY | XXX YYY | XXX YYY"`

## Phase 1 Verification

```bash
python scripts/00_inspect_raw.py --raw-root <PATH_TO_TARTANDRIVE2>
python scripts/01_pack_and_verify.py --max-seqs 2 --verify-only
pytest tests/ -v
```
