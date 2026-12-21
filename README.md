# Customer complaints in Kazakh and Russian

Which method gives the best accuracy for its cost on [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)?

**LoRA reached 78.85% field accuracy.** It gained 33.18 percentage points over four-shot prompting (paired 95% CI 31.21 to 35.16). QLoRA came within 0.10 points of LoRA but used more peak training memory in the one-GPU comparison.

## Test results

| Method | Field accuracy ± SD | Valid JSON | Hallucination rate | Peak training VRAM | Training time | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Four-shot | 45.67% ± 5.93 | 99.90% | Pending | N/A | 0 | 2.66 s |
| LoRA | 78.85% ± 0.22 | 100% | Pending | 6.03 GiB | 8 min 34 s | 4.31 s |
| QLoRA | 78.75% ± 0.42 | 100% | Pending | 6.95 GiB | 11 min 14 s | 6.22 s |

Accuracy averages four equally weighted fields across 333 complaints. SD is the sample standard deviation across seeds 42, 123 and 2026 in percentage points. Invalid JSON scores zero on all four fields. Latency covers the first 10 single requests per seed after warm-up. Other batches contain up to eight complaints. Training costs use one Kaggle T4 at seed 2026. Four-shot prompting requires no training.

The original [plan and rubric](EXPERIMENTS.md) specified 90 complaints across all seeds. The reduced manual review targets 20 shared complaints at seed 42, giving 60 outputs. The archived labels cover only part of the baseline. No comparable rate is available yet.

## Data and labels

[Training](data/train.csv) has 1,888 rows and [validation](data/val.csv) has 210. Together they contain 478 [KazSAnDRA reviews](data/raw/train_kazsandra_selected.xlsx) and 1,620 marked synthetic examples, 810 each from [Claude](data/raw/claude/) and [ChatGPT](data/raw/chatgpt/). See the [generation prompt](data/raw/generation_prompt.txt). The [test set](data/test.csv) contains 333 manually labeled Kaspi reviews. Each row includes its source URL. The model sees only the complaint, without catalog metadata.

- **Product** uses an English category in snake_case. Omit brand, color and model. Use `unknown` if the text does not identify the product.
- **Problem** describes what went wrong. Use `damaged` for defects, `wrong` for mismatched or missing goods and `late` for delays. A refund request does not change the problem class.
- **Request** records an explicit action only. Use `not_specified` when the customer reports a fault without asking for anything.
- **Language** is `kazakh`, `russian` or `mixed`. Map `mix` to `mixed` after the split. Score both sides after trimming, lowercasing and replacing whitespace and hyphens with underscores. Apply the [fixed synonyms](configs/product_synonyms.json) to products only.

| Complaint | Product | Problem | Request | Language |
|---|---|---|---|---|
| Чайник бракованный. | kettle | damaged | not_specified | russian |
| Не работает. | unknown | damaged | not_specified | russian |
| Үлкен болып келді. | unknown | wrong | not_specified | kazakh |

## Run the notebooks

Use a fresh GPU session with Internet access. [Pinned packages](requirements.txt) describe the evaluation environment. The optional raw-data split also needs scikit-learn, whose version is missing from the pins. Keep the published splits for comparison.

**Quick demo.** Open [04_evaluation_and_inf_demo.ipynb](notebooks/04_evaluation_and_inf_demo.ipynb) in Colab. Run the first eight setup cells through `generate_batch`. In the last cell under **Inference Demo**, change `complaint` and run that cell. It loads LoRA seed 42 and returns four JSON fields and a reply.

| Step | How to repeat |
|---|---|
| Split | From the repository root, run [prepare_data.ipynb](prepare_data.ipynb) in a separate copy. It uses seed 42 and stratifies by problem and language. Keep the test file unchanged. |
| Baseline | In Kaggle, run [01-few-shot.ipynb](notebooks/01-few-shot.ipynb). Each seed selects four training examples. |
| LoRA | In [02-lora.ipynb](notebooks/02-lora.ipynb), use two T4s and 8 accumulation steps. Run rank 8 at seed 42 and rank 16 separately at each seed. Restart between runs. |
| QLoRA | Run [03-qlora.ipynb](notebooks/03-qlora.ipynb) at rank 16 with one T4 and 16 accumulation steps for each seed. The original runs used Colab for 42 and 123 and Kaggle for 2026. The saved notebook uses Kaggle paths. |
| Memory check | Repeat LoRA with rank 16 and seed 2026. Set `CUDA_VISIBLE_DEVICES=0` before importing torch, use 16 accumulation steps and a separate output directory ending in `_single_gpu`. |
| Test | The evaluation notebook loads [LoRA weights](logs/lora/) and [QLoRA weights](logs/qlora/). Each run folder contains an adapter. Use the saved [predictions](test_results/) for analysis. The generation loop reproduces the nine runs with greedy decoding and up to 128 new tokens. |

Both adapters train for two epochs with AdamW, learning rate 0.0002, effective batch 32, dropout 0.05 and alpha twice the rank. Cross-entropy covers the assistant output only. Validation at seed 42 favored rank 16 (79.88%) over rank 8 (77.02%).

## Check a reported score

Run from the repository root. This reproduces mean LoRA accuracy from the saved field scores without a GPU.

```python
import json
from pathlib import Path
from statistics import mean, stdev

scores = []
for seed in (42, 123, 2026):
    path = Path(f"test_results/lora_seed{seed}.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 333
    scores.append(mean(r["accuracy"] for r in rows))
print(f"{mean(scores):.2%} ± {stdev(scores):.2%}")
```

[Bootstrap intervals](test_results/bootstrap_results.csv) use 10,000 paired draws over review IDs after averaging seeds. [Language results](test_results/language_results.csv) show LoRA accuracy of 83.17% in Russian, 72.74% in Kazakh and 70.71% on mixed text. See the [run log](experiment_log.csv) for failed attempts and evidence paths. Blank cells mean unavailable or inapplicable. Scores in the log are fractions.
