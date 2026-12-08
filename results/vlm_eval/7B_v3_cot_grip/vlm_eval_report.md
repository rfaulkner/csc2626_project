# Offline VLM Supervisor Benchmark (Qwen/Qwen2.5-VL-7B-Instruct)

- Views: `front_view,top_view` (`separate`), scope=`relevant`, cot=`True`, gripper_hint=`binary`
- Overall accuracy: **0.695** (implied matched uniform noise p ≈ **0.305**)
- Parse failure rate: 0.000 | Mean latency: **0.747s/query**

## Accuracy by Task & Variant

| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| sort | exec | 50 | 0.600 | 0.400 | 0.18 | 0.111 | 0.680 |
| sort | semantic | 50 | 0.960 | 0.040 | 0.52 | 0.923 | 0.767 |
| stack | exec | 50 | 0.800 | 0.200 | 0.90 | 0.844 | 0.749 |
| stack | semantic | 50 | 0.420 | 0.580 | 0.80 | 0.325 | 0.793 |

## Accuracy by True Subgoal Verb

- `pick` (n=163): **0.761**
- `put` (n=22): **0.636**
- `stack` (n=15): **0.067**

## Top Visual Confusions (z_true -> z_pred)

- `pick green cube` -> `pick red cube`: 13
- `pick yellow cube` -> `pick red cube`: 11
- `pick blue cube` -> `pick red cube`: 8
- `put green in green bin` -> `pick red cube`: 7
- `stack red on green` -> `pick green cube`: 6
- `pick red cube` -> `pick green cube`: 5
- `stack blue on red` -> `pick red cube`: 3
- `stack green on red` -> `pick red cube`: 1
- `stack yellow on blue` -> `pick red cube`: 1
- `pick yellow cube` -> `pick blue cube`: 1
- `stack yellow on blue` -> `stack blue on red`: 1
- `stack green on yellow` -> `pick blue cube`: 1
