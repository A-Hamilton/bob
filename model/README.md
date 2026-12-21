# A small model for Bob

Can an open 8-9B model write Bob scripts as well as Opus? This folder holds the eval, the
training data and a Colab notebook that tunes the model two ways and grades it.

- `eval/tasks.py`: 39 plain-English modeling requests, each with a reference script.
  `eval/grade.py` runs a script through the real Bob binary and checks it ran, every part is
  closed, and size, volume, holes and pieces match the request (millimetres or metres both pass).
  `eval/protocol.py` is the two-turn protocol: write, then one repair after Bob's report.
- `results/opus/`: Opus's answers and grades under that protocol, written without running Bob.
  39 of 39 on the first try.
- `data/pairs.jsonl`: 402 request and script pairs, every script checked with Bob (no warnings,
  every part closed). None of them repeats an eval object. `data/build_dataset.py` turns them into
  `train.jsonl` (883 chat examples: writing, fixing a broken script from Bob's error, and keeping a
  good one) and `dev.jsonl` (20 held out).
- `colab/bob_model.ipynb`: open it in Colab, pick a GPU and run all. A T4 uses Qwen3-8B in 4-bit;
  an A100 uses Qwen3.5-9B in bf16. Arms: base model with and without Bob's reference, a
  weight-space write of the reference into one layer, a LoRA fine-tune, and the LoRA with the
  reference. `colab/bobmodel.py` holds the code.

Weight-space programming here follows arXiv 2611.26841, where frontier-model editors mostly
measured the shift a prompt causes in the residual stream and wrote it into the weights. The
notebook does that step automatically: it measures the shift Bob's reference causes on real Bob
answers and writes it into one layer's MLP bias, with the layer and strength picked on the dev set.
Those papers tested it on short word tasks with 0.5B to 14B models, so a whole language is a hard
case for it; the LoRA arm is the practical comparison.

Grade any answers file: `python3 eval/grade.py grade answers.jsonl` (lines of `{"id", "script"}`).
