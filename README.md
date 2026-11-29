# Adapting a model without data or compute

Features, transfer, LoRA, in-context learning and example selection, all reimplemented in NumPy.

**Léo Mégret**  
MSc Computational Linguistics, Université Paris Cité

> **Repository status** — step 3 of 5.

---

## Why this repository

In my final Master's year, in a pair lab, we wrote six lines of `peft` to run a
LoRA fine-tune. They worked. I could not have explained a single one of their
arguments.

We then compared that LoRA with in-context learning, on two examples chosen by
hand and never questioned, and drew a conclusion from it.

This repository takes that work up again, around a single question. How do you
adapt a model to a task when you have neither much data nor much compute.

I start with what our submission did not contain: the simple method.

---

## Steps

| | Step | Modules | Tests | Detailed note (French) |
|---|---|---|---:|---|
| **1** | The baseline to beat: features and logistic regression | `src/donnees.py`, `src/traits.py` | 26 | [`traits-et-regression-logistique`](notes/traits-et-regression-logistique.md) |
| **2** | Transfer learning: three regimes, and a lesson in method | `src/transfert.py` | 14 | [`apprentissage-par-transfert`](notes/apprentissage-par-transfert.md) |
| **3** | LoRA: six lines of `peft`, explained | `src/lora.py` | 18 | [`lora`](notes/lora.md) |

**58** tests in total.

---

## What each step found

**1. The baseline to beat: features and logistic regression**  
The first word alone, 70 dimensions, beats a full 274-dimension bag of words (0.429 against 0.357). Dictionary definitions are structured: the first word is the hypernym.

**2. Transfer learning: three regimes, and a lesson in method**  
The from-scratch control reaches 0.379 against 0.407 for full fine-tuning, with σ = 0.086 on a 28-example test set. The table designates no winner, and we say so.

**3. LoRA: six lines of `peft`, explained**  
Rank 1 already works: 3.7 % of the parameters reach 0.369. And on a full fine-tune, 8 SVD directions out of 64 capture 88.7 % of `ΔW` — LoRA is a hypothesis about adaptation, and it is testable.

---

## Running it

```bash
python -m src.lora

python -m tests.test_traits
python -m tests.test_transfert
python -m tests.test_lora
```

---

## How I work

**Nothing to download.** The corpus is written into the code. All of my
Master's notebooks began with a `wget` to a university server or a Google Drive
mount. Two years later, half of them no longer run.

**Nothing is claimed without a measurement.** Every figure in this file
corresponds to a command you can re-run.

**Mistakes in my coursework are quoted, not erased.** Where a result I handed in
was wrong or incomplete, I say so and give the correct one.

**Negative results stay.** When an experiment shows the opposite of what I
expected, I write down what I found.

**The code is commented in French**, because that is the language I thought it
out in. The documentation is in English and in French.

---

*Français : [README_FR.md](README_FR.md)*
