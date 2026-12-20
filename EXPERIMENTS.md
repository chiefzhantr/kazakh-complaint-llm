# Research question

Which adaptation method — few-shot prompting, LoRA, or QLoRA — provides the best trade-off between extraction accuracy and computational cost for multilingual customer complaint processing using Qwen2.5-0.5B-Instruct?

## H1

LoRA finetuning will achieve higher exact-match accuracy averaged over the four JSON fields accuracy than few-shot prompting

## H2

QLoRA will reduce peak training GPU memory consumption compared to LoRA while maintaining accuracy within two percentage points of LoRA.


# Experimental configuration

- Base model: Qwen2.5-0.5B-Instruct
- Few-shot examples: 4
- LoRA ranks: 8, 16
- QLoRA quantization: 4-bit NF4
- Target modules: All 7 linear projections
- Training seeds: 42, 123, 2026
- Data split seed: 42
- Loss: Completion-only Cross-Entropy
- Main metric: Mean field-level Exact Match
- Main comparison: Selected LoRA vs Few-shot
- Confidence interval: Paired Bootstrap 95%

# Normalization rules

The same normalization rules are applied to predictions and ground-truth labels across all experimental setups

## Product

- Use lowercase English category names in snake_case
- Exclude brand names, models, colors or specifications.
- Normalize equivalent product names using the predefined synonym dictionary stored in `configs/product_synonyms.json`.
- Use `unknown` when the product cannot be identified from the complaint.

## Customer Request

- Use lowercase English labels in snake_case.
- Extract only explicitely expresses customer intentions.
- Use `not_specified` when no explicit request is present.

## Problem type

Allowed values: `damaged`, `wrong`, `late`

## Language

Allowed values: `kazakh`, `russian`, `mixed`

## Scoring

- Remove leading and trailing whitespaces
- Convert labels to lowercase.
- Replace ' ' and '-' with '_'
- Apply exact-match comparison after normalizaiton
- Invalid JSON receives zero points for all four fields.

# Hallucination rubric

A model output is considered hallucinated if it contains at least one of the following:

- A product unsupported by the complaint.
- A customer  request that was not explicitly experessed.
- Invented delivery dates, refund amounts or warranty terms.
- Unsupported claims about completed actions, approved refunds or replacements.

Generic apologies and reasonable support recommendations are not considred hallucinations.

Incorrect problem_type and language classifications are evaluated outputs containing at least one hallucation.

Formula: HR = (outputs_with_hall / total_eval_outputs) * 100%.

Hallucinations will be evaluated manually during final
testing using a fixed stratified subset of 90 test examples
shared across all methods and random seeds.

Each output, including both the structured JSON and the
generated reply, will receive a binary hallucination label.

Hallucination rate will not be used for model selection.

# Evaluation Metrics

## Primary Metric

Mean field-level exact-match accuracy accross four fields:

- product
- problem_type
- customer_request
- language

Each field contributes equally to the final score.
Predictions and ground-truth labels are normalized before comparison.

Invalid JSON output receive zero accuracy for all four fields.

## Secondary Metrics

- Per-field exact-match accuracy
- Valid JSON rate
- Manual hallucination rate
- Peak GPU memory (GB)
- Training time (minutes)
- Mean inference latency (ms/request)
- Number and percentage of trainable parameters

## Statistical Evaluation

Experiments are conducted using three random seeds: 42, 123 and 2026.

Results are reported as mean and sample standard deviation across seeds.

The primary comparison is between the selected LoRA configuration and the few-shot baseline.

A 95% paired bootstrap confidence interval is calculated using 10,000 resamples with replacement over the same test examples.

Per-example accuracy is averaged across seeds before bootstrap resampling. The confidence interval therefore captures uncertainty across test examples.

## Error Analysis

Performance is analyzed separately for Kazakh, Russian and mixed-language complaints.

## Model Selection

LoRA ranks are selected using validation field accuracy. The selected rank is reused for QLoRA.

The test set is evaluated only after all model selection and hyperparameter decisions have been finalized.