# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

The baseline ran for 5,000 steps on an RTX 4060 using Python 3.12.14 and PyTorch 2.6.0+cu118. All eight public tests passed. The lowest validation loss occurred at step 5,000. The following scores come from reloading that checkpoint.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1587 | 8.0291 | 4,902,400 |

**[Final report PDF](report/final_report.pdf)**

**Checkpoints** · [Problem 2 baseline](runs/baseline/best.pt) · [Problem 3 selection](runs/refinement/best.pt)

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

Open the [course repository](https://github.com/CSED342-Postech/HW8), click **Use this template**, and create your own public repository named `CSED342-HW8-STUDENT_ID`. Replace `STUDENT_ID` with your student ID and `YOUR_USERNAME` with your GitHub username in the following commands:

```bash
git clone https://github.com/YOUR_USERNAME/CSED342-HW8-STUDENT_ID.git
cd CSED342-HW8-STUDENT_ID
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

The tests cover the five model components, batch alignment, model size, and tokenizer round-trip.

## 3. Train, evaluate, and generate (Problem 2 Part B)

```bash
python train.py --out runs/reproduce_baseline --device cuda:0
python evaluate.py --checkpoint runs/baseline/best.pt --split val --device cuda:0
python evaluate.py --checkpoint runs/baseline/best.pt --split test --device cuda:0
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time" --device cuda:0
```

`--device auto` selects an available CUDA, or CPU device. Use `--device cuda:0` for a specific GPU. Default training uses batch size 16, 5,000 steps, and the provided model and training settings.

The original training command used `--out runs/baseline`. The trainer requires an empty directory, so the command above sends a fresh run to `runs/reproduce_baseline`. The evaluation and sampling commands use the submitted weights. Substitute the new run directory to evaluate the reproduction. The report includes the full 128-token continuation generated with the default seed 2026, temperature 0.8 and top-k 40.

## 4. Further improvements (Problem 3 — optional, up to 20 points)

All variants use the same 6 blocks, 8 heads, width 256, dropout 0.1, BPE-512 tokenizer, context 128, data splits and seed 2026. I measured validation PPL every 100 updates and selected the lowest value over all checkpoints. The evaluation batch size stays at 16.

### Reproduce the experiments

Run this PowerShell block at the repository root with the Python environment active. Each output directory must be empty or new. To reproduce one row, run just that row's command and its variant setting. For Bash, prefix the training command with `HW8_VARIANT=rope` or the appropriate variant. The saved model configuration identifies the architecture for evaluation.

```powershell
$env:HW8_VARIANT = "post"
python train.py --module model_refined --config configs/refined.json --out runs/p3_lr --device cuda:0
$env:HW8_VARIANT = "pre"
python train.py --module model_refined --config configs/refined.json --out runs/p3_pre --device cuda:0
$env:HW8_VARIANT = "rope"
python train.py --module model_refined --config configs/refined.json --out runs/p3_rope --device cuda:0
python train.py --module model_refined --config configs/refined_b32.json --out runs/p3_rope32 --device cuda:0
$env:HW8_VARIANT = "swiglu"
python train.py --module model_refined --config configs/refined.json --out runs/p3_swiglu --device cuda:0
python train.py --module model_refined --config configs/refined_b32.json --out runs/p3_swiglu32 --device cuda:0
Remove-Item Env:HW8_VARIANT
```

Keep the optional model within 5M parameters and use the same dataset and evaluation procedure, including the fixed BPE tokenizer with vocabulary size 512 and context length 128. If you attempt Problem 3, briefly explain each method you tried, why you chose it, and what the results show. Compare measured validation PPL and parameter counts with the baseline model (Problem 2), and cite any resources used. Optional results do not replace the required result table.

| Method / change (optional) | Validation PPL ↓ | Parameters |
| :--- | ---: | ---: |
| Baseline (Problem 2) | [TODO] | [TODO] |
| Your experiment | [TODO] | [TODO] |

Add rows as needed if you attempt this problem; otherwise, you may omit this table. Make a separate, meaningful commit for each improvement or experiment, and push your changes to GitHub as you work.

**Evaluation:** Up to 20 additional points will be awarded based on a qualitative assessment of your work, considering the improvement in validation PPL, the variety and depth of the methods attempted, the quality of implementation, and the explanation and analysis of results. A lower PPL alone does not guarantee full credit. Meaningful attempts that do not improve PPL will also be considered.

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
