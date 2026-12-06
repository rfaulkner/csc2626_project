# Offline VLM Supervisor Benchmark (Qwen/Qwen2.5-VL-7B-Instruct)

- Views: `front_view,top_view` (`separate`), scope=`relevant`, cot=`False`
- Overall accuracy: **0.450** (implied matched uniform noise p ≈ **0.550**)
- Parse failure rate: 0.000 | Mean latency: **0.222s/query**

## Accuracy by Task & Variant

| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| sort | exec | 50 | 0.580 | 0.420 | 0.18 | 0.111 | 0.208 |
| sort | semantic | 50 | 0.720 | 0.280 | 0.52 | 0.462 | 0.209 |
| stack | exec | 50 | 0.180 | 0.820 | 0.90 | 0.111 | 0.216 |
| stack | semantic | 50 | 0.320 | 0.680 | 0.80 | 0.375 | 0.253 |

## Accuracy by True Subgoal Verb

- `pick` (n=163): **0.528**
- `put` (n=22): **0.000**
- `stack` (n=15): **0.267**

## Top Visual Confusions (z_true -> z_pred)

- `pick red cube` -> `pick green cube`: 21
- `pick red cube` -> `stack blue on red`: 18
- `pick green cube` -> `pick red cube`: 13
- `pick blue cube` -> `stack blue on red`: 10
- `put blue in blue bin` -> `pick blue cube`: 9
- `put green in green bin` -> `pick red cube`: 7
- `stack red on green` -> `pick red cube`: 6
- `pick blue cube` -> `stack red on green`: 6
- `put red in red bin` -> `pick red cube`: 6
- `pick red cube` -> `pick blue cube`: 4
- `stack yellow on blue` -> `stack blue on red`: 2
- `pick red cube` -> `pick yellow cube`: 2
