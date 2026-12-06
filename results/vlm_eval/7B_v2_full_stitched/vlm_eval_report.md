# Offline VLM Supervisor Benchmark (Qwen/Qwen2.5-VL-7B-Instruct)

- Views: `front_view,top_view` (`stitched`), scope=`full`, cot=`True`
- Overall accuracy: **0.610** (implied matched uniform noise p ≈ **0.390**)
- Parse failure rate: 0.000 | Mean latency: **1.984s/query**

## Accuracy by Task & Variant

| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| sort | exec | 50 | 0.580 | 0.420 | 0.18 | 0.111 | 1.934 |
| sort | semantic | 50 | 0.720 | 0.280 | 0.52 | 0.462 | 1.935 |
| stack | exec | 50 | 0.820 | 0.180 | 0.90 | 0.867 | 1.955 |
| stack | semantic | 50 | 0.320 | 0.680 | 0.80 | 0.400 | 2.112 |

## Accuracy by True Subgoal Verb

- `pick` (n=163): **0.749**
- `put` (n=22): **0.000**
- `stack` (n=15): **0.000**

## Top Visual Confusions (z_true -> z_pred)

- `pick blue cube` -> `pick red cube`: 16
- `pick green cube` -> `pick red cube`: 13
- `pick yellow cube` -> `pick red cube`: 12
- `put blue in blue bin` -> `pick blue cube`: 9
- `stack red on green` -> `pick red cube`: 7
- `put green in green bin` -> `pick red cube`: 7
- `put red in red bin` -> `pick red cube`: 6
- `stack blue on red` -> `pick red cube`: 4
- `stack yellow on blue` -> `pick red cube`: 2
- `stack green on red` -> `pick red cube`: 1
- `stack green on yellow` -> `pick blue cube`: 1
