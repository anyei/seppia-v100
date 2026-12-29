# Measurements

Everything here was measured on this machine, between 2026-12-25 and 2026-12-29:

| | |
|---|---|
| Card | one Tesla V100 PCIe 32 GB, **limited to 200 W**, PCIe 3.0 x16 |
| Processors | two AMD EPYC 7402 (24 cores each, AVX2) |
| RAM | 503 GB, measured 111 and 123 GB/s on the two processors |
| Software | Linux, driver 580.173.02, CUDA 12.8, Docker |

Your numbers will differ. For the four models with experts in RAM, the speed of your RAM matters as much as the card. A machine with one processor or slower RAM will write more slowly. A card with a higher power limit may be faster; that was not tried.

**How to read the speeds.** *Writing* is the speed over ten or twelve short questions (code, logic, translation, a story and so on; up to 400 tokens each), one after another, from the first token to the last. Temperature is 0 unless something else is said. The answers were read, because a fast engine that writes nonsense is worth nothing. *Reading* is the time until the first word of the answer.

## Overview

With the settings of the compose files, pictures switched on, one user:

| Model | File | Writing | Without drafter | Stock llama.cpp, same card |
|---|---|---|---|---|
| Qwen4-35B-A3B | UD-Q4_K_XL | **233 t/s** | 78 t/s (first version, before the own kernels) | 86 t/s, with its drafter |
| NemoChonk-Nano-95B | UD-Q4_K_XL | **134 t/s** | 99 t/s | not measured |
| Qwen3.8-27B | UD-Q4_K_XL | **110 t/s** | 34 t/s | 31 to 34 t/s, no drafter |
| Qwen3.8-Flash-Next | UD-Q4_K_XL | **89 t/s** | 52 t/s | 17 t/s, no drafter |
| NemoChonk-Flash-422B | MXFP4_MOE | **48.7 t/s**; 41.5 at its default temperature 1.0 | 35.8 t/s (16,384 context) | not measured |
| DeepSeek-V4.1-Flash-1214 | UD-Q4_K_XL | **46 t/s**; 37 to 43 the first time it sees a text | 37 t/s | 13 t/s |

The comparison with stock is not a race under equal conditions: the settings differ, and stock was mostly run without a drafter. Compare the columns without drafter for a fairer picture.

## Quality against stock llama.cpp

Both engines get the same model file and the same tokens. Then their opinions about the next word are compared at many places. *KL* says how far the two are apart: 0 is identical. *Same top word* says how often both would choose the same word. Two runs of stock itself also differ a little, because of rounding; that is the yardstick.

| Model | Places | Mean KL | Same top word | Stock against itself, KL |
|---|---|---|---|---|
| Qwen4-35B-A3B | 275 | 0.0050 | 98.2 % | 0.002 to 0.003 |
| Qwen3.8-27B | 275 | 0.00025 | 99.3 % | 0.0001 |
| Qwen3.8-27B, texts up to 10,000 tokens | 72 | 0.0010 | 100 % | |
| Qwen3.8-Flash-Next | 275 | 0.0011 | 98.9 % | 0.0004 to 0.0006 |
| NemoChonk-Nano-95B | 275 | 0.00056 | 98.5 % | 0.00019 |
| NemoChonk-Nano-95B, texts up to 10,000 tokens | 216 | 0.0013 | 96.8 % | 0.0012 |
| NemoChonk-Flash-422B | 187 | 0.00034 | 97.9 % | 0.00015 (same top word 97.0 %) |
| NemoChonk-Flash-422B, texts up to 10,000 tokens | 216 | 0.0008 | 98.1 % | 0.0010 |
| DeepSeek-V4.1-Flash-1214 | 231, four times | 0.0022 | 99.1 to 99.6 % | |

Where the top words differ, the two candidates are nearly always almost equally likely. These runs had no drafter. The drafter was checked separately, by letting stock read the finished answers: stock would have chosen the same word at 96 to 99 % of the places, as often as without a drafter.

## Pictures

Six pages of random words and numbers (950 in all), charts, shapes, dots and a photo:

| Model | Words right | Time for a page |
|---|---|---|
| Qwen4-35B-A3B | 950 of 950 | first word after 0.95 s |
| Qwen3.8-27B | 949 of 950 | first word after 2.75 s |
| Qwen3.8-Flash-Next | 950 of 950 | 4 s and more |
| NemoChonk-Nano-95B | 948 of 950 | 3 to 7 s, with the whole answer |
| NemoChonk-Flash-422B | 950 of 950 | 20 to 25 s, with the whole answer |
| DeepSeek-V4.1-Flash-1214 | 950 of 950 | the picture itself adds 0.1 to 0.7 s |

Charts, shapes and photos were described correctly by all of them.

## Each model

### Qwen4-35B-A3B
Fits on the card, with 131,072 tokens of context and four users.
- Reading 14,068 tokens: 3.5 s.
- Writing at temperature 0.7: 212 t/s.
- With the DFlash2 drafter instead of its built-in one: 249 t/s against 234 in the same session.
- The first working version wrote 146 to 151 t/s with the drafter. The kernels written for the V100 brought the rest.

### Qwen3.8-27B
A dense model that fits on the card.
- Reading 3,014 tokens: 3.5 s; 14,094 tokens: 17 s.
- Writing depends on the text, because the drafter guesses some texts better: JSON 122 t/s, translation 96, Spanish 79.
- Four users at once: about 97 t/s together. Then the drafter no longer helps.

### NemoChonk-Nano-95B
Experts partly in RAM (45 GiB).
- Reading 5,000 tokens: 3.3 s; 13,449: 7.6 s; 99,573: 57 s.
- Changing the last question of a chat of 125,738 tokens: 0.2 s instead of 70 s, thanks to the saved states.
- Four users at once: about 50 t/s each.

### Qwen3.8-Flash-Next
Experts partly in RAM.
- Reading 101,253 tokens: 83 s (1,224 tokens/s). Two facts hidden in the text were found.
- Writing after such a text: 87 t/s, no slower than before it.
- Four users at once: 87 t/s together.

### NemoChonk-Flash-422B
36 layers with 512 experts each, 216 GB. About 40 % of the experts a token needs are found on the card, the processors compute the others.

| New text | Until the first word |
|---|---|
| 328 tokens | 3.5 s |
| 604 | 5.6 s |
| 970 | 16.3 s |
| 1,798 | 16.5 s |
| 3,386 | 17.1 s |
| 6,698 | 19.0 s |
| 11,091 | 20.2 s |
| 53,063 | 101 s |
| 103,100 | 198 s |

The step near 860 tokens is known: above it all experts cross the bus to the card once, and that takes about 16 s however short the text is. Drafting depth 1, 2, 3 gave 44, 48 and 48 t/s.

### DeepSeek-V4.1-Flash-1214
40 layers, 15,360 experts, 289 GB, plus a word table of 209 GB that stays on the SSD. A fast SSD is needed.

**Writing**, ten short questions, pictures switched off: 46 to 47 t/s when their rows of the word table are already in RAM, 37 to 43 t/s the first time. Long answers: an essay 40 t/s (temperature 0), a program 55 t/s (temperature 1). The first version wrote 33 to 36 t/s.

**Reading text that it has never seen.** Here the SSD sets the pace: each token needs 48 small reads from the word table, and this SSD does 24,000 to 30,000 of them per second.

| New text | Until the first word | The version before |
|---|---|---|
| 835 tokens | 4.0 to 4.6 s | 6.0 to 6.7 s |
| 5,100 to 5,700 | 11 to 15 s, once 21 s | 23 to 26 s |
| 11,400 | 20 to 22 s | 26 to 36 s |

With the rows in RAM it reads about 700 tokens/s.

**Very long texts**, measured with the first version:

| Text | Reading | Writing after it |
|---|---|---|
| 4,574 tokens | 399 tokens/s | 28 t/s |
| 67,311 | 586 | 33 |
| 130,011 | 569 | 28 |
| about 234,000 | about 460 | 26 |

All hidden facts were found at every length. The first answers after the start are slower.

## Measure it yourself

- `seppia bench` measures speed without a server.
- `seppia ppl` gives the perplexity of a text, to compare with another engine.
- For KL, both engines must see the same tokens. Take the tokens from one engine and send them to both, then compare the log-probabilities of the next word.

If you measure on another V100 (16 GB, SXM2, higher power limit, other processors), please open an issue with the numbers and your hardware.
