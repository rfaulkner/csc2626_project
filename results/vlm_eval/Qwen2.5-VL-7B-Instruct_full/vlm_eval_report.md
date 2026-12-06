# Offline VLM Supervisor Benchmark (Qwen/Qwen2.5-VL-7B-Instruct)

- Views: `front_view,top_view` (`stitched`), scope=`full`, cot=`True`
- Overall accuracy: **0.435** (implied matched uniform noise p ≈ **0.565**)
- Parse failure rate: 0.000 | Mean latency: **0.783s/query**

## Accuracy by Task & Variant

| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| sort | exec | 50 | 0.440 | 0.560 | 0.18 | 0.000 | 0.783 |
| sort | semantic | 50 | 0.680 | 0.320 | 0.52 | 0.462 | 0.780 |
| stack | exec | 50 | 0.100 | 0.900 | 0.90 | 0.111 | 0.767 |
| stack | semantic | 50 | 0.520 | 0.480 | 0.80 | 0.575 | 0.801 |

## Accuracy by True Subgoal Verb

- `pick` (n=163): **0.478**
- `put` (n=22): **0.045**
- `stack` (n=15): **0.533**

## Top Visual Confusions (z_true -> z_pred)

- `pick red cube` -> `stack red on green`: 48
- `pick green cube` -> `put red in red bin`: 11
- `pick red cube` -> `put red in red bin`: 10
- `put blue in blue bin` -> `pick blue cube`: 9
- `pick blue cube` -> `stack red on green`: 6
- `pick blue cube` -> `stack blue on red`: 5
- `put red in red bin` -> `pick red cube`: 5
- `put green in green bin` -> `put red in red bin`: 5
- `stack blue on red` -> `stack red on green`: 3
- `pick yellow cube` -> `stack red on yellow`: 2
- `pick green cube` -> `pick red cube`: 2
- `put green in green bin` -> `pick red cube`: 2
