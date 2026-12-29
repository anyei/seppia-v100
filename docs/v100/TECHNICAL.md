# Technical overview

What had to change so that seppia runs on a Tesla V100, and what to know before changing more. Base: seppia v0.8.5, commit `3a77db58`.

## What the V100 has, and what it lacks

| | V100 (`sm_70`) | What seppia expects (`sm_86` and newer) |
|---|---|---|
| Memory | 32 GB HBM2, about 1.1 TB/s | similar or slower, often less of it |
| Matrix units (tensor cores) | **f16 only**, instruction `mma.m8n8k4` | bf16, int8, 1 bit, tf32, larger shapes |
| fp8 | none | in newer cards |
| Asynchronous copy into shared memory, hardware barriers | none | used in most kernels |
| Shared memory per block | 96 KB (98,304 bytes) | 100 KB and more |
| Integer dot product | `dp4a` | the same, and int8 tensor cores |

So the card has the memory speed, but most of seppia's kernels use instructions that it does not know.

## Three layers of work

**1. Make everything run.** `src/kernels/common/sm70.cuh` replaces each missing instruction by a small program with the same register layout. The kernels stay as they are, and newer cards see no change. Integer products, loads and copies give the same bits; sums of floating point numbers can differ in the last digits. This is right but slow: one emulated matrix instruction is about 65 real ones.

**2. Write own kernels where the time goes.** The engine was profiled, separately for reading and writing, and the largest part was replaced each time. All of these files end in `_sm70`:

| Job | File in `src/kernels` | How |
|---|---|---|
| bf16 and int8 products, long texts | `blas/bf16_gemm_sm70.cu`, `common/sm70_gemm.cuh` | inputs scaled into f16, V100 tensor cores |
| Quantized layers, long texts | `moe/wgemm_kq_sm70.cu` | the same |
| Quantized layers, writing | `dense/s8tc_sm70.cu` | `dp4a` on tiles |
| Small bf16 matrices, writing | `dense/bf16_gemv_sm70.cu` | f32 |
| Expert "up" and "down", writing | `moe/up_kq_sm70.cu`, `moe/down_kq_sm70.cu`, `moe/slots_kq_sm70.cu` | `dp4a` |
| MXFP4 experts (NemoChonk) | `moe/mxfp4_up_sm70.cu`, `moe/mxfp4_decode_sm70.cu` | f16 tensor cores or plain arithmetic, by shape |
| Attention, long texts | `attn/gqa_prefill_dense_sm70.cu`, `attn/gqa_prefill_sparse_i8_sm70.cu`, `attn/mla_prefill_sm70.cu`, `attn/qsa_score_sm70.cu` | f16 tensor cores |
| Gated delta net, long texts | `gdn/prefill_sm70.cu` | f16 tensor cores |
| Attention in the picture part | `src/models/common/vision/kernels/attention_sm70.cuh` | f16 tensor cores; 8 times faster than emulated |

Each of them takes certain shapes and formats only. For anything else it says no before it starts, and the general kernel does the work. So an unusual model file still runs, only slower.

**3. Let the processors compute experts.** For the four large models most experts are in RAM. Copying each missing one to the card for every token would take far too long. `src/models/common/spill/` holds a pool of threads that computes them in place with AVX2, while the card computes the experts it has:

- With two processors, each expert is split into two shares, and each processor works on the share in its own RAM (`node_rows.*`).
- Popular experts move to the card while the model writes.
- Long texts are read differently: the missing experts cross the bus once per piece of text and are computed on the card. That is why `--prefill-chunk` matters.
- MXFP4 experts are computed with 16-bit integers (`mxfp4_s16*`), and the processors start reading the experts that will probably be needed before the card has chosen them.
- Buffers that the card and the processors share are placed in the RAM next to the card. Before, their place was chance and cost up to 10 % of the writing speed.
- Experts that move to the card are copied in small pieces by a thread of their own, so that they do not block the results on the bus.
- `SEPPIA_KEEP_EXPERTS=FILE` keeps the prepared experts in a file on a RAM file system, for a quick next start (NemoChonk with MXFP4 experts, DeepSeek).

**DeepSeek only:**

- The word table is read with many requests at once (`SEPPIA_PLE_IO=direct`), and the rows of the next word are asked for while the drafter still works.
- The drafter goes on guessing while the chance that all guesses are right is at least 0.45. Before, each single word had to reach 0.6.
- Many small steps on the card were joined, because a small kernel costs 4 to 8 microseconds whatever it does: `deepseek/small_copies.h`, `mhc::expand_to_norm`.

## Changes that are not about the V100

Found on the way; they apply to every card:

- The memory planner no longer lets saved states push experts off the card without need.
- A first request of more than 8,192 tokens with experts in RAM no longer hangs.
- Large pictures followed by long texts no longer run out of memory.
- Tool calls of DeepSeek-V4.1-Flash-1214 are understood.
- The start succeeds with a smaller reading piece when the planned one does not fit.
- The port answers "still loading" with the progress while a model loads, and the log shows it.

## Choices for this card

- The memory of a conversation is int8 (`kv=int8`). fp8 does not exist here. DeepSeek uses bf16.
- The fast 1-bit output head of seppia is off, because it is slow when emulated. `SEPPIA_PRUNED_UNEMBED=1` turns it on.
- Numbers in f16 end at 65,504. The kernels scale each row or block, so that large values do not become infinite.

## Rules for the next kernel

1. **Profile first**, reading and writing apart, and take the largest part.
2. **Find the floor.** Time the same memory reads without any arithmetic. If the kernel is near that, leave it.
3. **Choose it at run time** for `cc >= 70 && cc < 80` only. Newer cards keep their path.
4. **Same bits in any batch.** Choose a kernel by shape, never by the number of tokens, or the same question gets another answer when others use the server.
5. **Short code for kernels that run once per layer.** Their instructions are never in the cache, and loading them can take longer than the work.
6. **96 KB of shared memory**, and registers: 1,024 threads per block leave 64 each. Too much shared memory fails at the start of the kernel, not in the compiler.
7. **`__shfl_sync` inside a condition that differs between lanes hangs the card.**
8. **Test against exact sums in fp64**, with one error per token or expert, never one sum over all. Run memcheck, racecheck and synccheck. Compile for `sm_80`, `sm_89` and `sm_120` too.
9. **Then check the whole engine:** KL against stock, answers read, speed old against new in the same hour.

## Another model

`seppia doctor FILE` says whether the model family is known, and `seppia plan FILE` whether it fits.

- **Known family, other sizes:** it should run, but perhaps on slow general kernels. Check the quality first, then profile.
- **Not tried on the V100:** Qwen3.6, Muse Glimmer, Inkling-2. Some of their paths still ask for `sm_80`; search for `cc_major` and `cc() <` in the family's folder.
- **Unknown family:** see seppia's own [module guide](../MODULES.md).

## Known limits

- One model over several V100s (`--peer-gpus`) does not work for these families.
- NemoChonk-Flash has no kernel yet for new texts of 900 to 8,000 tokens with experts in RAM: they take at least 16 seconds.
- With experts in RAM, the same question at temperature 0 can get a slightly different answer, because processor and card round differently.
- Tests that are known to fail are listed in [How to build](BUILD.md).
