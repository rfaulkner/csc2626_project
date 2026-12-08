# Offline VLM Supervisor Benchmark (Qwen/Qwen2.5-VL-7B-Instruct)

- Views: `front_view,top_view` (`separate`), scope=`relevant`, cot=`True`, gripper_hint=`color`
- Overall accuracy: **0.740** (implied matched uniform noise p ≈ **0.260**)
- Parse failure rate: 0.000 | Mean latency: **0.684s/query**

## Accuracy by Task & Variant

| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| sort | exec | 50 | 0.600 | 0.400 | 0.18 | 0.111 | 0.677 |
| sort | semantic | 50 | 1.000 | 0.000 | 0.52 | 1.000 | 0.687 |
| stack | exec | 50 | 0.800 | 0.200 | 0.90 | 0.844 | 0.676 |
| stack | semantic | 50 | 0.560 | 0.440 | 0.80 | 0.500 | 0.695 |

## Accuracy by True Subgoal Verb

- `pick` (n=163): **0.791**
- `put` (n=22): **0.682**
- `stack` (n=15): **0.267**

## Top Visual Confusions (z_true -> z_pred)

- `pick green cube` -> `pick red cube`: 13
- `pick yellow cube` -> `pick red cube`: 12
- `pick blue cube` -> `pick red cube`: 8
- `put green in green bin` -> `pick red cube`: 7
- `stack red on green` -> `pick green cube`: 4
- `stack blue on red` -> `pick red cube`: 3
- `stack green on red` -> `pick red cube`: 1
- `stack yellow on blue` -> `pick red cube`: 1
- `stack yellow on blue` -> `stack blue on red`: 1
- `stack green on yellow` -> `pick green cube`: 1
- `pick red cube` -> `pick green cube`: 1
