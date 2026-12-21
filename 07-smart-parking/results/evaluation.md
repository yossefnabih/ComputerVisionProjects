# Parking occupancy evaluation

Every bay in every frame after a 5 s start-up. Detected state changes are matched one-to-one to true
changes (same bay, same direction, -1 s to +15 s); unmatched detections are false changes (flicker,
false alarms). Delay = median time from a true change to its report.

| Clip | Detector | Accuracy | F1 (occupied) | False changes | Missed changes | Median delay |
|---|---|---|---|---|---|---|
| seed1 | MOG2 only (background subtraction) | 39.51% | 0.077 | 73 | 13/86 | 0.4 s |
| seed1 | Edge energy, per frame | 99.34% | 0.995 | 0 | 0/86 | 0.1 s |
| seed1 | Edge + hysteresis, 3-frame persistence (default) | 99.26% | 0.994 | 0 | 0/86 | 0.3 s |
| seed1 | Edge + hysteresis, 12-frame persistence | 98.15% | 0.985 | 0 | 0/86 | 1.2 s |
| seed1 | Default + MOG2 motion gate | 99.26% | 0.994 | 0 | 0/86 | 0.3 s |
| seed2 | MOG2 only (background subtraction) | 42.47% | 0.076 | 87 | 24/99 | 0.2 s |
| seed2 | Edge energy, per frame | 99.40% | 0.995 | 0 | 0/99 | 0.0 s |
| seed2 | Edge + hysteresis, 3-frame persistence (default) | 99.24% | 0.994 | 0 | 0/99 | 0.3 s |
| seed2 | Edge + hysteresis, 12-frame persistence | 97.85% | 0.982 | 0 | 0/99 | 1.2 s |
| seed2 | Default + MOG2 motion gate | 99.23% | 0.993 | 0 | 0/99 | 0.3 s |
| seed3 | MOG2 only (background subtraction) | 43.35% | 0.079 | 81 | 16/92 | 0.4 s |
| seed3 | Edge energy, per frame | 99.11% | 0.992 | 2 | 1/92 | -0.2 s |
| seed3 | Edge + hysteresis, 3-frame persistence (default) | 99.11% | 0.992 | 0 | 1/92 | 0.3 s |
| seed3 | Edge + hysteresis, 12-frame persistence | 98.04% | 0.983 | 0 | 1/92 | 1.5 s |
| seed3 | Default + MOG2 motion gate | 98.57% | 0.987 | 0 | 2/92 | 0.3 s |

**Held-out clip** (rendered after the settings were fixed; nothing was tuned on it):

| Clip | Detector | Accuracy | F1 (occupied) | False changes | Missed changes | Median delay |
|---|---|---|---|---|---|---|
| seed4 (held out) | MOG2 only (background subtraction) | 42.15% | 0.074 | 78 | 22/94 | 0.3 s |
| seed4 (held out) | Edge + hysteresis, 3-frame persistence (default) | 99.27% | 0.994 | 0 | 0/94 | 0.3 s |
