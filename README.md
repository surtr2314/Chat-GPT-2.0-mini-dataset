# Tiny GPT — trained on *War and Peace*

A character-level GPT (decoder-only Transformer) built from scratch in PyTorch,
trained on Leo Tolstoy's **War and Peace** instead of the usual Tiny Shakespeare
corpus.

The model architecture follows a minimal "GPT from scratch" build
(`notebook_06`): multi-head masked self-attention, feedforward networks,
residual connections, layer normalization, and stacked Transformer blocks.
**The architecture is unchanged — only the training data is different.**
The goal of this repo is to train the same GPT on a new dataset and report
the results.

## What this demonstrates

The same model, fed a different corpus, learns that corpus's style. Trained on
War and Peace, the character-level model picks up Tolstoy's prose rhythm,
punctuation, dialogue formatting, and (imperfectly) English word structure —
all learned one character at a time, with no built-in notion of words.

## Architecture

| component | value |
|---|---|
| tokenization | character-level |
| context length (block_size) | 64 |
| embedding dim | 128 |
| attention heads | 4 |
| Transformer blocks | 4 |
| dropout | 0.1 |
| optimizer | AdamW (lr 3e-4) |

Each Transformer block is pre-norm:

```
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

## How it differs from the base notebook (`notebook_06`)

- **Dataset**: Tiny Shakespeare → War and Peace (Karpathy's char-rnn corpus).
- **Train/validation split**: last 10% held out to measure generalization,
  so we report *validation* loss, not only training loss.
- **Loss logging + plot**: training/validation loss saved to `loss_curve.png`.
- **Before/after samples**: text generated from the untrained vs trained model,
  to make the learning visible.

## Run

```bash
pip install torch matplotlib
python tiny_gpt_warpeace.py
```

The script downloads the corpus automatically on first run. A GPU (e.g. Colab)
is recommended; it also runs on CPU, just slower.

Outputs:
- `tiny_gpt_warpeace.pt` — trained weights
- `loss_curve.png` — training/validation loss curve

## Results

**Corpus:** 3,196,213 characters, vocab size 83
(upper/lowercase letters, punctuation, plus French accented characters such as
`à é ä` that appear throughout Tolstoy's text).

**Model size:** 821,331 parameters.

**Training:** 30 epochs, 300 steps/epoch, AdamW (lr 3e-4) on a Colab GPU.
Loss fell steadily with no overfitting — validation loss tracked (and stayed
slightly below) training loss the whole way, which is expected here because
dropout is active during training but disabled during evaluation.

| | epoch 0 | epoch 29 |
|---|---|---|
| train loss | 2.6539 | 1.4222 |
| val loss | 2.3717 | 1.3845 |

**Loss curve:**

![loss curve](loss_curve.png)

**Sample before training** (random weights — pure noise):

```
He saidp-x/kOzXEMXAjP(jà)MpXB=àG)jOf;
j.!CrvX?2Om1"-.K*FiTB*-uWé2P0TPGN
UKOLIKzgUéAAhjdPCX"i,gtu6 QKYe4jNoRr6j-ä8jtEzXrS45MaLmkmXvuDG
```

**Sample after training:**

```
He said...

"There?" camed Bourienning... He was column, and commanded to hard
already that necessary behind stoom. I don't that do or reminded
right from the night soldier, but is he.

BeHills played and said from and her when with a story and sheight in a
less confused selects. Are were went to whole story, could her seake clear and me.

Please more estance.
"Praps you new presenting on-shouted me, and I have a complet danced at the bad of
my front merely cartsmain house heard that the ball many, the
```

After training, the model produces mostly real English words, quoted dialogue,
paragraph breaks, and sensible punctuation — and even reconstructs character
names from the novel (e.g. *Bourienning* ← Bourienne). Sentence-level meaning is
still shaky and some non-words appear, which is expected for a tiny
character-level model that must learn spelling from scratch.

## Notes & limitations

- Character-level modeling means the model must learn spelling from scratch;
  expect plausible-looking but not always real words.
- This is a *tiny* GPT for educational purposes, not a reproduction of the full
  GPT-2 (which uses BPE subword tokenization, far more parameters, and a much
  larger training corpus).

## Credits

- Architecture: minimal GPT build, in the lineage of Andrej Karpathy's
  nanoGPT / "Let's build GPT" work.
- Dataset: War and Peace, from Karpathy's char-rnn data
  (`cs.stanford.edu/people/karpathy/char-rnn/warpeace_input.txt`).
