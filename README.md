# DebateEvo: Evidence-aware Simulation for Human-like Social Bot Generation

This repository contains the code for DebateEvo. It keeps the detector-guided DPO loop of EvoBot, and adds two evidence-aware preference inputs: a debate-based human gate, and symbolic assistance for candidate ranking. A short post-DPO symbolic SFT stage then carries the debate evidence into the next-round generator. The DPO trainer still consumes the standard `prompt`, `chosen`, and `rejected` columns.

The training process consists of three stages:

1. **Preprocessing:** Build graph tensors and per-user tweet text for one community.
2. **Supervised Fine-Tuning (SFT):** Fine-tune the base LLM on human posts from that community.
3. **Adversarial Training (DPO):** Co-adapt the generator and a BotRGCN detector. Debate selects machine-like boundary humans, symbolic scores assist preference ranking, and one epoch of symbolic SFT follows each DPO update.

## File Structure

```
.
├── Codes/
│   ├── config.json             # Full method: community, DPO, debate, and symbolic settings
│   ├── requirements.txt
│   ├── sft.py                  # Stage 2: supervised fine-tuning
│   ├── train.py                # Stage 3: adversarial DPO loop
│   ├── data/
│   │   ├── df_clean/           # Community tables copied from Datasets
│   │   ├── raw_data/           # Tables read by sft.py and train.py
│   │   │   └── preprocess.py
│   │   ├── processed_data/     # Embeddings, graph tensors, id_tweet.json
│   │   ├── sft_data/           # Instruction data produced by sft.py
│   │   └── dpo_data/           # Preference pairs for each DPO epoch
│   ├── models/
│   │   ├── discriminator.py    # BotRGCN, plus BIC / LMBot / SATAR adapters
│   │   ├── generator.py
│   │   ├── feature_extrator.py # RoBERTa feature extraction
│   │   ├── SFT/                # Merged SFT checkpoints
│   │   ├── DPO/                # Merged DPO and symbolic-SFT checkpoints
│   │   └── Detector/           # Detector checkpoints
│   ├── utils/                  # Debate gate, symbolic assistance, rewrite, DPO pool
│   └── evaluation/             # In-loop detection and cross-detector comparison
├── Datasets/
│   └── df_clean/
│       └── community_4/        # Community dataset for reproduction
└── README.md
```

`Codes/` contains the implementation, and `Datasets/` contains the community dataset. The data directories under `Codes/` include local inputs and generated intermediate files.

Held-out detector adapters load `models/BIC-main/TwiBot20/model.py` and `models/LMBot-main/GNNs.py` (with `RGT.py` and `SimpleHGN.py`). Those files come from the original detector repositories.

## Setup

### 1. Environment

Install Git LFS and download the dataset files from the repository root:

```bash
git lfs install
git lfs pull
cd Codes
```

All subsequent commands are executed from the `Codes/` directory.

```bash
pip install -r requirements.txt
```

Key packages are PyTorch, Transformers, TRL, PEFT, Datasets, Pandas, NumPy, scikit-learn, PyTorch Geometric, and PyYAML.

Model weights are loaded from the official Hugging Face Hub, `https://huggingface.co`. A local directory is used when it already contains the model. This code does not redirect Hub downloads to a mirror.

### 2. Configuration

`config.json` is the full method. `train.py` reads it from the `Codes/` directory.

- `community`: community index. Override with the environment variable `TARGET_COMM`.
- `DPO_trainer.beta`: `0.2`.
- `generator_training.epoch`: `5` outer rounds.
- `pipeline.human_debate_max_calls`: `100` debate calls per round.
- `pipeline.dpo_lambda_symbolic`: `0.1`. The detector score remains the main preference signal.
- `salf_symbolic.sft_epochs`: `1` post-DPO symbolic SFT epoch.
- `discriminator.pretrain_epochs`: `120` BotRGCN epochs on each updated graph.

Devices are chosen from free GPU memory at startup. Debate and symbolic rewriting use an OpenAI-compatible API. Put the key in the environment. Do not write it into `config.json`.

```bash
export DEEPSEEK_API_KEY=...
```

The paper setting uses `deepseek-chat` at `https://api.deepseek.com`. The key is read from `DEEPSEEK_API_KEY` and is not printed.

## Data Preparation

Copy the provided dataset into the working data directory:

```bash
mkdir -p data
cp -r ../Datasets/df_clean data/
```

Use one community, numbered `COMM`. The commands below use community `4`.

1. **Community tables.** Place the cleaned community under `data/df_clean/community_{COMM}/`:

    * `human_user_info.json`
    * `tweet.json`
    * `human_tweet.json`
    * `bot_tweet.json`
    * `edge.csv`
    * `label.csv`
    * `split.csv`

2. **Preprocessing.** `data/raw_data/preprocess.py` reads that directory and writes `data/processed_data/community_{COMM}/`, including `id_tweet.json` and `human_data/*.pt`. The community list is the `for comm in [...]` loop at the bottom of `preprocess.py`. Set it to the community you are running, then:

    ```bash
    python data/raw_data/preprocess.py
    ```

3. **Tables for SFT and DPO.** `sft.py` and `train.py` read `data/raw_data/community_{COMM}/`:

    * `user_summary.json` (the same user records as `human_user_info.json`)
    * `tweet.json`
    * `edge.csv`
    * `label.csv`

    They also read `data/processed_data/community_{COMM}/id_tweet.json` and the tensors in `human_data/`.

`sft.py` builds `data/sft_data/community_{COMM}/sft_data.jsonl` when that file is absent.

## Training Process

### Stage 1: Supervised Fine-Tuning — `sft.py`

This fine-tunes the generator on human posts so that later DPO starts from a community-adapted model. The default base model is Llama-2-7B-chat (`--model llama2_7b`).

```bash
python sft.py \
    --model llama2_7b \
    --comm 4 \
    --epochs 5 \
    --data-num 1024 \
    --input result \
    --parent_directory ./models/SFT
```

**Arguments:**

* `--model`: `llama2_7b` (default), `qwen2_5_3b`, or another name supported by `sft.py`.
* `--comm`: community index. Default is `0`. Pass the same index as `config.json`.
* `--epochs`: SFT epochs. Default is `5`.
* `--data-num`: number of human users sampled into the SFT file. Default is `1024`.
* `--input`: prefix of the adapter directory. Default is `result`.
* `--parent_directory`: where SFT checkpoints are saved. Default is `./models/SFT`.

**Output:** `models/SFT/sft_merged_ckp_{COMM}`. `train.py` loads this directory at startup.

### Stage 2: Adversarial Training — `train.py`

Run this after Stage 1. `config.json` `community` must match `--comm`.

```bash
python train.py
```

Each outer round does the following:

1. **Rewrite.** The current generator rewrites bot posts.
2. **Embeddings.** RoBERTa tweet embeddings are updated from the rewritten posts.
3. **Detector.** BotRGCN is trained again on the updated graph.
4. **Debate gate.** Humans are ranked by ascending detector \(P(\mathrm{human})\). Up to `human_debate_max_calls` accounts are debated. Accounts the judge does not call human enter the preference pool.
5. **DPO data.** Candidate replies are ranked by the detector score plus \(\lambda\) times a symbolic score. Pairs are written as `prompt` / `chosen` / `rejected`.
6. **DPO update.** The generator is trained with `DPOTrainer`.
7. **Symbolic SFT.** One epoch of SFT on debate-informed rewrites, saved beside the DPO checkpoint.

**Outputs:**

* Detector checkpoints in `models/Detector/`.
* Preference files in `data/dpo_data/community_{COMM}/`.
* Generator checkpoints in `models/DPO/community_{COMM}/merged_ckp_{epoch}`.
* Symbolic SFT checkpoints in `models/DPO/community_{COMM}/merged_ckp_{epoch}_symbolic`. The next round loads the symbolic checkpoint when that stage is enabled.

`TRAIN_SMALL_RUN=1` shrinks the debate budget, the symbolic sample, and the number of outer rounds. Use it only to check that the pipeline starts.

## Evaluation

From the `Codes/` directory:

```bash
python evaluation/evaluate_all.py bot-only --config evaluation/configs/detection_comm4.yaml
python evaluation/evaluate_all.py cross-detector --config evaluation/configs/cross_detector_comm4.yaml
```

`bot-only` scores the in-loop BotRGCN detector. `cross-detector` scores the same generator outputs with BotRGCN, BIC, LMBot, and SATAR. Point the paths inside each yaml at the `data/processed_data/community_{COMM}` and `models/Detector` produced by `train.py`.

## Models

* **SFT:** `models/SFT/sft_merged_ckp_{COMM}`
* **DPO:** `models/DPO/community_{COMM}/merged_ckp_{epoch}`
* **Symbolic SFT:** `models/DPO/community_{COMM}/merged_ckp_{epoch}_symbolic`
* **Detector:** `models/Detector/`