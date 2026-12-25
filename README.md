# Discrete Diffusion Language Model

A local, character- and word-level non-autoregressive Discrete Diffusion Language Model (DDLM) for conversational text.

The project uses masked/absorbing-state diffusion to train Transformer denoisers on DailyDialog and optional
Blended Skill Talk data. Training can mask random positions or Bot reply spans specifically. Sampling supports
char/word vocabularies, confidence-based unmasking, repetition penalties, chat history, and a browser UI.

## Environment

Tested on Windows with PowerShell and an NVIDIA GTX 1070 Ti. No mixed precision or `torch.compile` is used.

```powershell
py -3.14 -m venv .venv-cu126
& ".\.venv-cu126\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install torch datasets
```

Use a PyTorch build matching CUDA 12.6 when installing for GTX 1070 Ti support.

## Prepare dialogue data

The preparer reads local JSONL/CSV/TXT files or DailyDialog sources and writes alternating dialogue lines:

```text
User: Hello!
Bot: Hi! How can I help?
```

```powershell
python .\prepare_dialogue_data.py --external-dir .\external_dialog_sources --keep-val-data data\chat_real_val.txt --output-dir data
```

Optionally merge Blended Skill Talk into training only:

```powershell
python .\prepare_dialogue_data.py --merge-dataset anezatra/blended-skill-talk --merge-limit 15000 --keep-val-data data\chat_real_val.txt --dry-run
python .\prepare_dialogue_data.py --merge-dataset anezatra/blended-skill-talk --merge-limit 15000 --keep-val-data data\chat_real_val.txt --output-dir data
```

`--keep-val-data` preserves the existing DailyDialog validation file. `--dry-run` prints extracted pairs without
writing train or validation text.

## Train

Word-level reply training example:

```powershell
& ".\.venv-cu126\Scripts\python.exe" .\discrete_diffusion.py --mode train --data .\data\chat_real_train.txt --val-data .\data\chat_real_val.txt --tokenizer word --mask-mode reply --device cuda --sequence-length 64 --stride 16 --batch-size 32 --steps 15000 --dimension 256 --layers 6 --heads 8 --dropout 0.1 --weight-decay 0.01 --checkpoint-every 1000 --eval-every 1000 --checkpoint .\checkpoints\chat_word_experiment.pt
```

Useful flags include `--dropout`, `--weight-decay`, `--batch-size`, `--steps`, `--min-freq`, `--vocab-cap`,
`--warmup-steps`, `--min-lr-ratio`, `--init-checkpoint`, `--stride`, and `--val-data`.

The runner script backs up data/checkpoints and launches an experiment:

```powershell
.\run_experiment.ps1 -Dropout 0.1 -WeightDecay 0.01 -BatchSize 32 -Steps 5000
```

## Chat

```powershell
& ".\.venv-cu126\Scripts\python.exe" .\discrete_diffusion.py --mode chat --checkpoint .\checkpoints\chat_word_experiment_best.pt --device cuda --reply-masks 10 --temperature 0.7 --top-k 30 --repetition-penalty 1.3 --unmask-mode confidence --remask-mode low-confidence
```

You can also launch the local web interface:

```powershell
& ".\.venv-cu126\Scripts\python.exe" .\ui.py
```

## Lessons learned so far

- Reply masking is parallel across the sequence, but reply-only targets need careful normalization and low-noise
  fallback behavior.
- `<EOS>` may terminate replies naturally, while `<PAD>` and `<UNK>` should be blocked during generation.
- Raw masked cross-entropy is a more useful training metric than the previous weighted VLB for reply-only runs.
- Validation should stay separately sourced and deterministic: keep DailyDialog as the validation corpus.
- `*_best.pt` checkpoints preserve the lowest validation CE observed during a run.
- Direct VRAM window indexing and precomputed reply masks are available, but the GTX 1070 Ti benchmark is not always
  faster for every short 50-step run.

## Upcoming layered approach

The next planned version (`discrete_diffusion_layered.py`) will live alongside the baseline script and test a 2-stage layered (coarse-to-fine, non-autoregressive) approach: Stage 0 drafts the core content/skeleton, and Stage 1 fills in glue words while learning to repair ~12% random adjacent-word swaps in parallel. Both stages stay 100% non-autoregressive and keep the 6k word vocabulary and DailyDialog-only validation split for fair comparison against `discrete_diffusion.py`.
