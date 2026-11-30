# How the small model does

The spending agent has to run on a phone, so its model has to ship at 1 GB
or less. These tables score the agent, through the same harness and
settings, with:

- **the teacher**, `qwen3.8-27b-fp8-v5`: Qwen3.8-27B in FP8 on vLLM, the
  model whose sessions the student learns from;
- **the untuned student**, `qwen3.5-0.8b-…`: Qwen3.5-0.8B as released;
- **the trained student**, `qwen3.5-0.8b-grpo-r3-…`: the same 0.8B after
  distillation on the teacher's sessions and then reinforcement learning,
  the model the app ships. `qwen3.5-0.8b-sft-r7-bf16` is the same model
  after distillation alone, so the two show what each step adds.
  `qwen3.5-0.8b-grpo-r2-…` and `qwen3.5-0.8b-sft-r3-bf16` are the
  previous release and its distilled model.

The last part of a run's name is how it was served: `fp16` or `bf16` on
vLLM, or a llama.cpp GGUF (`q8_0`, `q4_k_m`) through `llama-server`, the
kind of file that ships. The `GGUF` column gives that file's size. Runs on
`dev-novel` end in `-dev-novel`.

`dev` is 280 cases over seven locales: till receipts as OCR reads them,
order emails, bank notifications, wallet screens, casual notes and messages
that aren't spending. `dev-novel` is the same mix at merchants and with item
names invented for it, so no model can have seen them: a model that reads
receipts scores about the same on both, one that remembers shops drops on
`dev-novel`. Neither is ever trained on.

`record_core` is the share of cases where the record is right on whether
it is spending, the amount, the currency, the merchant and the category;
`record_all` adds the date, the time, the payment instrument and the tags.
`false approvals` is the share of cases the app would have approved
without review while the record was wrong, the safety number. *Reading a
grade* in [README.md](README.md) defines every column, and *Running a
baseline* shows how to score a model of your own.

<!-- board:begin -->
Suite `dev` (`ba5103a047a0ddd7`, 280 cases)

Agent contract `7fcba05bea99d624` (the current contract).

| run | GGUF | n | record_core (95% CI) | record_all | reward | amount | merchant | category | tags | false approvals | tools/case |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b-fp8-v5 | — | 274 | 0.887 (0.85–0.92) | 0.792 | 0.959 | 0.99 | 0.98 | 0.90 | 0.96 | 0.175 | 2.19 |
| qwen3.5-0.8b-grpo-r3-q4_k_m | Q4_K_M, 0.53 GB | 274 | 0.869 (0.83–0.91) | 0.770 | 0.942 | 0.96 | 0.99 | 0.91 | 0.95 | 0.190 | 1.47 |
| qwen3.5-0.8b-grpo-r3-q8_0 | Q8_0, 0.81 GB | 274 | 0.858 (0.81–0.90) | 0.781 | 0.961 | 0.97 | 0.97 | 0.88 | 0.95 | 0.146 | 1.66 |
| qwen3.5-0.8b-grpo-r3-bf16 | — | 274 | 0.854 (0.81–0.89) | 0.766 | 0.950 | 0.97 | 0.97 | 0.89 | 0.94 | 0.161 | 1.62 |
| qwen3.5-0.8b-sft-r7-bf16 | — | 274 | 0.828 (0.78–0.87) | 0.748 | 0.952 | 0.97 | 0.97 | 0.85 | 0.94 | 0.124 | 2.47 |
| qwen3.5-0.8b-grpo-r2-bf16 | — | 274 | 0.807 (0.76–0.85) | 0.682 | 0.947 | 0.96 | 0.99 | 0.86 | 0.92 | 0.117 | 1.43 |
| qwen3.5-0.8b-grpo-r2-q4_k_m | Q4_K_M, 0.53 GB | 274 | 0.807 (0.76–0.85) | 0.675 | 0.937 | 0.95 | 0.98 | 0.85 | 0.93 | 0.128 | 1.66 |
| qwen3.5-0.8b-sft-r3-bf16 | — | 274 | 0.807 (0.76–0.85) | 0.708 | 0.892 | 0.96 | 0.98 | 0.86 | 0.94 | 0.226 | 2.61 |
| qwen3.5-0.8b-grpo-r2-q8_0 | Q8_0, 0.81 GB | 274 | 0.803 (0.76–0.85) | 0.697 | 0.950 | 0.96 | 0.98 | 0.86 | 0.93 | 0.113 | 1.65 |
| qwen3.5-0.8b-q8_0 | Q8_0, 0.81 GB | 274 | 0.226 (0.18–0.28) | 0.029 | 0.203 | 0.72 | 0.60 | 0.37 | 0.15 | 0.799 | 4.93 |
| qwen3.5-0.8b-fp16 | — | 274 | 0.197 (0.15–0.24) | 0.026 | -0.097 | 0.56 | 0.45 | 0.33 | 0.15 | 0.577 | 5.25 |
| qwen3.5-0.8b-q4_k_m | Q4_K_M, 0.53 GB | 274 | 0.117 (0.08–0.16) | 0.018 | 0.221 | 0.71 | 0.49 | 0.28 | 0.12 | 0.748 | 1.33 |

Suite `dev-novel` (`2b88fe090a58ac9a`, 280 cases)

Agent contract `7fcba05bea99d624` (the current contract).

| run | GGUF | n | record_core (95% CI) | record_all | reward | amount | merchant | category | tags | false approvals | tools/case |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b-grpo-r3-bf16-dev-novel | — | 275 | 0.818 (0.77–0.87) | 0.716 | 0.943 | 0.99 | 0.99 | 0.84 | 0.89 | 0.156 | 2.17 |
| qwen3.5-0.8b-sft-r7-bf16-dev-novel | — | 275 | 0.811 (0.76–0.86) | 0.709 | 0.940 | 0.99 | 0.99 | 0.83 | 0.89 | 0.131 | 2.95 |
| qwen3.5-0.8b-grpo-r3-q8_0-dev-novel | Q8_0, 0.81 GB | 275 | 0.807 (0.76–0.85) | 0.705 | 0.940 | 0.99 | 0.98 | 0.84 | 0.89 | 0.156 | 2.25 |
| qwen3.8-27b-fp8-v5-dev-novel | — | 275 | 0.807 (0.76–0.85) | 0.705 | 0.910 | 0.99 | 0.97 | 0.81 | 0.90 | 0.211 | 2.53 |
| qwen3.5-0.8b-grpo-r2-q8_0-dev-novel | Q8_0, 0.81 GB | 275 | 0.793 (0.75–0.84) | 0.636 | 0.927 | 0.97 | 0.98 | 0.83 | 0.86 | 0.145 | 1.62 |
| qwen3.5-0.8b-grpo-r2-bf16-dev-novel | — | 275 | 0.771 (0.72–0.82) | 0.622 | 0.923 | 0.97 | 0.98 | 0.80 | 0.86 | 0.149 | 1.46 |
| qwen3.5-0.8b-grpo-r3-q4_k_m-dev-novel | Q4_K_M, 0.53 GB | 275 | 0.771 (0.72–0.82) | 0.673 | 0.903 | 0.98 | 0.95 | 0.81 | 0.89 | 0.207 | 1.89 |
| qwen3.5-0.8b-grpo-r2-q4_k_m-dev-novel | Q4_K_M, 0.53 GB | 275 | 0.760 (0.71–0.81) | 0.607 | 0.924 | 0.96 | 0.97 | 0.80 | 0.87 | 0.127 | 1.60 |
| qwen3.5-0.8b-sft-r3-bf16-dev-novel | — | 275 | 0.760 (0.71–0.81) | 0.629 | 0.877 | 0.97 | 0.98 | 0.79 | 0.87 | 0.225 | 2.86 |
<!-- board:end -->
