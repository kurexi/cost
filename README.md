# Cost spending agent

The agent behind Cost, a spending tracker for iPhone and Mac. You share a
receipt, an order email, a bank notification or a quick note, and the agent
turns it into a spending record: merchant, amount, currency, date, payment
method, category and tags, with how confident it is.

**iOS app:** [Cost 2 on the App Store](https://apps.apple.com/us/app/cost-2/id6743996037)
(iPhone and iPad, iOS 26 or later).

**Models on Hugging Face** (Qwen3.5-0.8B trained for this agent, as GGUF):

- [kurexi/cost-0.8b-q8](https://huggingface.co/kurexi/cost-0.8b-q8):
  `Q8_0`, 0.81 GB, the one the app ships.
- [kurexi/cost-0.8b-q4_k_m](https://huggingface.co/kurexi/cost-0.8b-q4_k_m):
  `Q4_K_M`, 0.53 GB, smaller, a little weaker on names it has never seen.
- [kurexi/cost-0.8b-lora](https://huggingface.co/kurexi/cost-0.8b-lora):
  the LoRA adapter for Qwen3.5-0.8B that both are made from, to train
  further from.

How to run them: [USAGE.md](USAGE.md).

```mermaid
flowchart LR
    content["Receipt, email,<br/>notification or note"] --> model
    subgraph agent["Spending agent"]
        model["0.8B model"] <--> tools["Six tools"]
    end
    tools <--> ledger[("Your ledger<br/>records, categories,<br/>tags, the agent's memory")]
    model --> draft["Draft record<br/>with its confidence"]
    draft --> review["You review"]
    review --> ledger
```

It is built for a model small enough to ship with the app, so it doesn't
rely on what the model remembers. It looks things up in your own records
first (how you filed this merchant before, which categories and tags you
use, what it noted last time), and it never invents a category or tag:
anything new comes back as a proposal for you to accept.

## A 0.8B model does the job

A 27B model reads these well, but it can't ship with an app. So the 27B is
the teacher: Qwen3.5-0.8B is trained on its sessions, then with
reinforcement learning on the agent's own reward, and quantized to a GGUF
under 1 GB. The app ships it at 8 bits (`Q8_0`, 0.81 GB), published on
Hugging Face as [kurexi/cost-0.8b-q8](https://huggingface.co/kurexi/cost-0.8b-q8)
(`qwen3.5-0.8b-grpo-r3-q8_0.gguf`, the "0.8B trained, shipped" row below);
the 4-bit file (`Q4_K_M`, 0.53 GB) is
[kurexi/cost-0.8b-q4_k_m](https://huggingface.co/kurexi/cost-0.8b-q4_k_m).

All of them run the same agent on the same 280 cases (`dev`: receipts,
emails, bank and wallet notifications, notes and non-spending messages in
seven languages). `dev-novel` is the same mix with the merchants and item
names invented, so a score there can't come from having seen the shop
before. The shipped 0.8B scores as well as its teacher on `dev-novel`.
The 4-bit file is as good on `dev` but falls behind there (77% against
81%), and on every suite it files more wrong records without asking,
which is why the 8-bit one ships.

- **Records right**: whether it is spending, the amount, the currency, the
  merchant and the category are all right.
- **Wrong records it would file unreviewed** is the safety number: the
  record was wrong but confident enough (0.8 or more, in one of your
  categories) that the app would have filed it without asking.
- **Tool calls** and **ran out of tool budget** show how the model uses
  the six tools below. A wasted call is one that was refused, repeated,
  unknown or invalid.

<!-- board:begin -->
```mermaid
xychart-beta
    title "Records right on dev (record_core)"
    x-axis ["27B teacher", "0.8B as released", "0.8B trained, shipped", "0.8B trained, 4-bit"]
    y-axis "share of 280 cases" 0 --> 1
    bar [0.887, 0.226, 0.858, 0.869]
```

| | weights | records right on `dev` | on `dev-novel` (names never seen) | wrong records it would file unreviewed | tool calls a case (wasted) | ran out of tool budget |
|---|---|---|---|---|---|---|
| 27B teacher | Qwen3.8-27B, FP8 | 89% (85%–92%) | 81% | 18% | 2.2 (0.1) | 1% of cases |
| 0.8B as released | Qwen3.5-0.8B, Q8_0, 0.81 GB GGUF | 23% (18%–28%) | not run | 80% | 4.9 (2.5) | 38% of cases |
| 0.8B trained, shipped | Qwen3.5-0.8B, Q8_0, 0.81 GB GGUF | 86% (81%–90%) | 81% | 15% | 1.7 (0.1) | 5% of cases |
| 0.8B trained, 4-bit | Qwen3.5-0.8B, Q4_K_M, 0.53 GB GGUF | 87% (83%–91%) | 77% | 19% | 1.5 (0.1) | 5% of cases |
<!-- board:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/charts/fields-dark.svg">
  <img alt="Share of dev cases with each field right, for the 27B teacher, the 0.8B as released and the shipped 0.8B" src="eval/charts/fields-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/charts/languages-dark.svg">
  <img alt="Records right on dev by language, for the 27B teacher, the 0.8B as released and the shipped 0.8B" src="eval/charts/languages-light.svg">
</picture>

The full scores are in [eval/BENCHMARK.md](eval/BENCHMARK.md).

## On real receipts

`dev` is generated. `dev-receipts` is 128 real till receipts, nearly all
Malaysian, from the dataset
[dhiaznaidi/receiptdatasetssd300v2](https://www.kaggle.com/datasets/dhiaznaidi/receiptdatasetssd300v2).
They come from 72 shops, and no receipt from those shops is used in
training. The photos were read with macOS's own OCR, so the agent gets
what the app's OCR hands it: one line per piece of text, with labels and
amounts often on different lines. The right answers come from the
dataset's labels. The merchant also counts as right under the trading name
its receipt prints, when that differs from the legal company name in the
label.

| | weights | records right on `dev-receipts` | amount right | wrong records it would file unreviewed | tool calls a case (wasted) | ran out of tool budget |
|---|---|---|---|---|---|---|
| 27B teacher | Qwen3.8-27B, FP8 | 80% (73%–87%) | 95% | 27% | 3.1 (0.1) | 2% of cases |
| 0.8B as released | Qwen3.5-0.8B, FP16 | 26% (18%–34%) | 59% | 71% | 3.4 (1.4) | 15% of cases |
| 0.8B trained, shipped | Qwen3.5-0.8B, Q8_0, 0.81 GB GGUF | 80% (73%–87%) | 91% | 20% | 3.2 (0.1) | 2% of cases |
| 0.8B trained, 4-bit | Qwen3.5-0.8B, Q4_K_M, 0.53 GB GGUF | 79% (72%–86%) | 90% | 24% | 2.9 (0.1) | 4% of cases |

The shipped 0.8B gets as many of these records right as the teacher. It
is a little behind on the amount (91% against 95%). Its 11 wrong amounts
fall into the usual traps: the amount before tax or service charge (3),
the cash handed over (3), the total before cash rounding (2), one line or
a subtotal (1), and two others. It also files more of its wrong records
without asking than on `dev` (20%).
[eval/real_receipts_eval.ipynb](eval/real_receipts_eval.ipynb) scores the
untuned model and the teacher, and [eval/sft.ipynb](eval/sft.ipynb) trains
on the other receipts of the dataset, beside the generated train suites.

`dev-cord` is 194 more real receipts, from Indonesian shops and
restaurants in [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
(CC-BY-4.0), mostly restaurants and cafés. Each labels every amount
apart (total, subtotal, tax, service charge, cash handed over, change), so
it tests picking the total among them. The text is the dataset's own
labelled words, cleaner than the app's OCR. The shop's name and the date
were removed for privacy, so the right merchant and date are empty, as the
agent's instructions ask when the content doesn't show them.

| | weights | records right on `dev-cord` | amount right | wrong records it would file unreviewed | tool calls a case (wasted) | ran out of tool budget |
|---|---|---|---|---|---|---|
| 27B teacher | Qwen3.8-27B, FP8 | 44% (38%–52%) | 98% | 51% | 2.3 (0.1) | 2% of cases |
| 0.8B as released | Qwen3.5-0.8B, FP16 | 1% (0%–3%) | 65% | 75% | 5.2 (2.6) | 53% of cases |
| 0.8B trained, shipped | Qwen3.5-0.8B, Q8_0, 0.81 GB GGUF | 89% (85%–93%) | 98% | 4% | 1.8 (0.0) | 0% of cases |
| 0.8B trained, 4-bit | Qwen3.5-0.8B, Q4_K_M, 0.53 GB GGUF | 89% (84%–93%) | 98% | 5% | 1.6 (0.0) | 0% of cases |

The teacher finds the total as often, but half the time it names a
merchant the receipt doesn't show; the trained 0.8B, which trained on
CORD's other receipts, leaves it empty.

## Six tools, a small budget

The model has only these six tools, and every one of them reads the
user's own ledger or the agent's own notes. There is no web search and no
general tool use: anything the content doesn't say has to come from the
user's past records.

| tool | what it answers | calls a session |
|---|---|---|
| `queryMerchants` | a merchant as the user spells it, matched loosely enough for OCR ("TESCO STORES 3297" finds "Tesco"): how often they buy there, the categories they file it under and the latest one, tags, amounts, cards, the last date, and the latest records there | 3 |
| `queryRecords` | past records by id (full details and saved text) or by merchant, category, tag, a word or number, an amount or dates, grouped with counts, amounts and latest individual records | 4 |
| `queryCategories` | the user's categories by title, with the merchants and amounts under each | 3 |
| `queryTags` | the user's tags, how many records carry each, its first and last dates, and what is under it | 3 |
| `calculator` | one arithmetic expression, so the model never adds amounts in its head | 8 |
| `memory` | the agent's own notes, kept across sessions (at most 1,000 characters) | 2 reads, 1 edit |

At most 12 calls a session in all, over at most 10 model rounds. A
repeated query is answered from a cache with a note that it reveals nothing
new; a call past its limit is refused, and a second refusal ends the tool
phase.

## Trained on its own harness

The 0.8B isn't trained to use tools in general. It is trained on exactly
this agent: these six tools, this budget, these prompts and this answer
schema.

- **Distillation.** The teacher runs the agent over generated users, each
  with a ledger of past records, tags and memory, and over real receipts
  (the training splits of both receipt datasets above, never their test
  receipts) and messages that aren't spending. Every request the agent
  sent in a session the teacher got right is rebuilt by replaying the
  session through the same loop (the tool answers, refusals and compaction
  as the agent produced them) and rendered with the student's chat
  template exactly as the server renders it. So the student learns each
  next step from what the harness really shows it, including when to stop
  calling tools.
- **Reinforcement learning.** The student then plays whole sessions of the
  real loop, on a shuffled mix of every kind of case: a fresh ledger, the real tools, the budget, compaction, and
  the answer sampled under the same JSON grammar the server enforces. Each
  session is graded by the evaluation's own grader. Every wasted call costs
  reward, and so does a wrong record confident enough to be filed without
  review.

The last two columns of the benchmark show the result: before training,
the 0.8B wastes calls and often spends its whole budget; after it, it
calls fewer tools than its teacher and rarely wastes one.

Step by step, distillation is what makes the 0.8B get records right
(20% to 83% on `dev`). Reinforcement learning adds a little more (85%) and
cuts its tool calls by a third, but it also leaves it more confident when
it is wrong: it would file 16% of records wrong without asking, against
12% after distillation alone. Turning it into an 8-bit GGUF costs nothing
measurable: the shipped file scores within the margin of error of it on
every suite (86% against 85% on `dev`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/charts/path-dark.svg">
  <img alt="Records right on dev and dev-novel, and wrong records filed unreviewed, at each step from the 0.8B as released to the shipped file" src="eval/charts/path-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/charts/tools-dark.svg">
  <img alt="Tool calls a case, useful and wasted, for the teacher and each step of the 0.8B" src="eval/charts/tools-light.svg">
</picture>

The charts are drawn from the graded runs by
[eval/charts.py](eval/charts.py).

## How a session runs

```mermaid
flowchart TD
    content["Shared content<br/>receipt, order email, bank notification, note"] --> limit{"Over 4,000 characters?"}
    limit -- yes --> manual["Not read: record it by hand"]
    limit -- no --> prompt["Prompt<br/>instructions, today's date, your currency,<br/>your categories and tags, the agent's memory, the content"]
    prompt --> toolround["Model: tool round"]
    toolround -- "tool calls" --> tools["Your ledger<br/>queryMerchants · queryRecords · queryCategories · queryTags<br/>calculator · memory"]
    tools -- "answers, within the budget" --> toolround
    toolround -- "no more calls, budget spent, or 10 rounds" --> answer["Model: the answer<br/>one JSON record under a bounded schema"]
    answer --> settle["Settle<br/>names snapped onto your own spelling,<br/>an unknown category or tag kept as a proposal"]
    settle --> draft["Draft record with its confidence"]
    draft --> review["Review"]
    answer -- "not spending" --> skipped["Nothing recorded"]
```

The model talks to any OpenAI-compatible server (llama-server, Ollama, LM
Studio, vLLM). Long sessions are compacted as they go, so a small context
window is enough.

## Acknowledgements

This builds on other people's work.

**Models.** The student,
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), is the base of
every published file, and the teacher is
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B-FP8). Both are by the
Qwen team.

**Data.**
- [CORD](https://github.com/clovaai/cord): S. Park, S. Shin, B. Lee,
  J. Lee, J. Surh, M. Seo and H. Lee, "CORD: A Consolidated Receipt Dataset
  for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019.
  It is used under CC-BY-4.0, through
  [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2).
  `train-cord` and `dev-cord` are made from it, and `dev-cord` is published
  here under the same licence.
- [dhiaznaidi/receiptdatasetssd300v2](https://www.kaggle.com/datasets/dhiaznaidi/receiptdatasetssd300v2)
  on Kaggle gives the real receipts of `train-receipts` and `dev-receipts`.
  They aren't redistributed here.

**Methods.**
- LoRA: E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language
  Models", 2021, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- GRPO: Z. Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical
  Reasoning in Open Language Models", 2024,
  [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

**Software.**
- [llama.cpp](https://github.com/ggml-org/llama.cpp) converts, quantizes
  and serves the GGUF files.
- [vLLM](https://github.com/vllm-project/vllm) serves the teacher and the
  unquantized student.
- Training uses [PyTorch](https://pytorch.org),
  [Transformers](https://github.com/huggingface/transformers),
  [PEFT](https://github.com/huggingface/peft) and
  [safetensors](https://github.com/huggingface/safetensors), with
  [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
  for Qwen3.5's DeltaNet layers.
- [XGrammar](https://github.com/mlc-ai/xgrammar) keeps sampled answers
  within the JSON schema.
- Apple's Vision framework, through
  [PyObjC](https://github.com/ronaldoussoren/pyobjc), reads the receipt
  photos.

## More

- [USAGE.md](USAGE.md): running the agent on your own ledger.
- [eval/README.md](eval/README.md): the evaluation suites, the grader, how
  the 0.8B was distilled and trained, and what is published.
