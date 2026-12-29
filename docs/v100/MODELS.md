# Model guide

Every model has its own compose file in [`deploy/v100`](../../deploy/v100). It holds the settings that were tested. All of them read pictures, use a drafter and listen on the same port, so run one at a time.

## Which one?

- **First try, chat, coding help:** Qwen4-35B-A3B. By far the fastest, and four people can use it at once.
- **The least RAM:** Qwen4-35B-A3B or Qwen3.8-27B. Both used 35 GB here, partly for chats that are not in use. The engine sizes some of that by the RAM it finds, so a smaller machine may do; that was not tried.
- **A larger model that still feels quick:** NemoChonk-Nano-95B or Qwen3.8-Flash-Next.
- **The largest, if you have 256 GB of RAM or more:** NemoChonk-Flash-422B or DeepSeek-V4.1-Flash-1214. Expect to wait when they read long texts.

## Files and folders

The compose files look in the folder `models/` at the top of the repository. If your models are elsewhere, set `MODELS_DIR` in `deploy/v100/.env` (copy `.env.example`). This is the layout:

| Folder | Files | From (Hugging Face) | Size |
|---|---|---|---|
| `Qwen4-35B-A3B/` | `Qwen4-35B-A3B-UD-Q4_K_XL-0000?-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF`, folder `UD-Q4_K_XL` | 36 GB |
| `Qwen4-35B-A3B/vision/` | `mmproj-BF16.gguf` | the same | 0.9 GB |
| `Qwen3.8-27B/` | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | `unsloth/Qwen3.8-27B-GGUF` | 18 GB |
| `Qwen3.8-27B/` | `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` | `neuralforgequantum/Qwen3.8-27B-DFlash2-GGUF` | 1.1 GB |
| `Qwen3.8-27B/vision/` | `mmproj-F16.gguf` | `unsloth/Qwen3.8-27B-GGUF` | 0.9 GB |
| `Qwen3.8-Flash-Next/` | `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000?-of-00004.gguf` | `unsloth/Qwen3.8-Flash-Next-GGUF`, folder `UD-Q4_K_XL` | 111 GB |
| `Qwen3.8-Flash-Next/` | `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | the same, top folder | 4.1 GB |
| `Qwen3.8-Flash-Next/vision/` | `mmproj-F16.gguf` | the same | 0.9 GB |
| `NemoChonk-Nano-95B/UD-Q4_K_XL/` | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000?-of-00002.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | 53 GB |
| `NemoChonk-Nano-95B/` | `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, `mmproj-F16.gguf` | the same | 6.9 GB |
| `NemoChonk-Flash-422B/MXFP4_MOE/` | `NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-0000?-of-00006.gguf` | `Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF` | 233 GB |
| `NemoChonk-Flash-422B/` | `chat_template.jinja` (the model file has none; without it answers may not stop) | `Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF`, top folder | small |
| `NemoChonk-Flash-422B/` | `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf`, `mmproj-NemoChonk-Flash-422B-A24B-Preview-Q8_0.gguf` | `ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF` | 11 GB |
| `DeepSeek-V4.1-Flash-1214/` | `DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-0000?-of-00009.gguf` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, folder `UD-Q4_K_XL` | 507 GB |
| `DeepSeek-V4.1-Flash-1214/` | `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, `mmproj-F16.gguf` | the same, top folder | 8.9 GB |

Two notes:
- Keep Qwen4's picture file in the `vision` subfolder.
- Makers update their files. On 2026-12-28 the public files of Qwen3.8-27B (main file) and Qwen3.8-Flash-Next (`mtp-` file) had other sizes than the ones tested here. The newer ones should work but were not tried.

Example, from the top folder of the repository:

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" --local-dir models/download
mkdir -p models/Qwen4-35B-A3B/vision
mv models/download/UD-Q4_K_XL/*.gguf models/Qwen4-35B-A3B/
mv models/download/mmproj-BF16.gguf models/Qwen4-35B-A3B/vision/
```

## Start and stop

```bash
cd deploy/v100
docker compose -f compose.qwen4.yml up -d        # start
docker compose -f compose.qwen4.yml logs -f      # watch
curl http://localhost:8003/v1/models             # lists the model when it is ready
docker compose -f compose.qwen4.yml down         # stop
```

While the model loads, every request gets a "still loading" answer with the progress.

| Model | Compose file | Context | At once | Start, files already in RAM | RAM used |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | `compose.qwen4.yml` | 131,072 | 4 | 38 s | 35 GB |
| Qwen3.8-27B | `compose.qwen3.8-27b.yml` | 131,072 | 4 | 18 s | 35 GB |
| NemoChonk-Nano-95B | `compose.nemochonk-nano.yml` | 131,072 | 1 | 30 s | 75 GB |
| Qwen3.8-Flash-Next | `compose.qwen3.8-flash-next.yml` | 131,072 | 1 | 80 s | 111 GB |
| NemoChonk-Flash-422B | `compose.nemochonk-flash.yml` | 131,072 | 1 | 2 min | 240 GB |
| DeepSeek-V4.1-Flash-1214 | `compose.deepseek-v4.1-flash.yml` | 262,144 | 1 | 3 min 20 s (always from the SSD) | 280 GB, plus up to 32 GB of cache |

From a disk the start takes as long as the disk needs for the files. The 233 GB of NemoChonk-Flash take about 8 minutes at 500 MB/s, and over 1.5 hours at 40 MB/s.

### NemoChonk-Flash: keep the experts in RAM

This model puts its experts (201 GiB) into a RAM file system. Start the small helper once, and they stay there while the server is stopped, so the next start takes about 2 minutes:

```bash
docker compose -f compose.nemochonk-flash.yml up -d keep-experts
docker compose -f compose.nemochonk-flash.yml up -d seppia
docker compose -f compose.nemochonk-flash.yml stop seppia     # the experts stay
docker compose -f compose.nemochonk-flash.yml down            # gives the RAM back
```

DeepSeek does not fit into 512 GB beside them. Give the RAM back before you start it.

### Two cards

Each model uses one card. To run a second one on another card, give it that card and another port:

```bash
GPU=1 PORT=8004 docker compose -f compose.qwen3.8-27b.yml up -d
```

For the same model twice, add a name of its own: `docker compose -p second -f ...`. This was not tried on real hardware with two cards; the tests here had one.

## Thinking levels

Send `reasoning_effort` in the request.

| Model | Levels | Default |
|---|---|---|
| Qwen4-35B-A3B | `none`, `low`, `high`, `xhigh` | `high` |
| Qwen3.8-27B | `none`, `low`, `medium`, `xhigh` | `xhigh` |
| Qwen3.8-Flash-Next | `none`, `low`, `xhigh` | `xhigh` |
| NemoChonk, both | `low`, `high`, `max` | `high` |
| DeepSeek-V4.1-Flash-1214 | `none`, `low`, `high`, `max` | `high` |

## What the settings mean

| Setting | Meaning |
|---|---|
| `--ctx` | how many tokens a conversation can have, answer included |
| `--max-batch` | how many conversations run at once. More of them leave less room on the card for experts |
| `--drafter`, `--drafter-path` | a small helper model that guesses the next words. The large model checks every guess, so the quality stays, and the writing gets much faster |
| `--draft-tokens` | how many words it guesses at a time |
| `SEPPIA_MIN_CONFIDENCE` | keep a guess only if the drafter is at least this sure. DeepSeek: go on guessing while the chance that all guesses so far are right is at least this |
| `SEPPIA_PLE_IO=direct` | DeepSeek's word table (209 GB) is read from the SSD with many requests at once, instead of one after the other |
| `SEPPIA_PLE_CACHE` | how much RAM may be used for rows of that table that were already read |
| `--quant=kv=int8` | the memory of the conversation in 8 bits. The V100 has no fp8; DeepSeek uses `bf16` |
| `--vram-budget=auto` | use all free memory of the card |
| `--spill-mode=hybrid` | experts that are not on the card are computed by the processor |
| `--prefill-chunk` | how large the pieces are in which long texts are read. Larger is faster for models with experts in RAM, but needs room on the card |
| `--checkpoint-slots` | saved states. If you change only the last question of a long chat, it goes on at once |
| `--kv-host-budget` | normal RAM for chats that are not in use, so that going back to one is quick |
| `--vision=dynamic` | the picture part stays in RAM and visits the card only while a picture is read |
| `--max-images`, `--max-image-tokens` | raised, so that only the context length limits the pictures |
| `cap_add: SYS_NICE` | lets the engine place each expert in the RAM next to the processor that computes it (machines with two processors) |
| `ulimits: memlock` | lets the engine lock RAM for the card |

For text only, replace the `--vision...` and `--quant=vision...` lines by `--no-vision`. That leaves a little more room on the card.

The most repeatable answers come with temperature 0. With experts in RAM even those can differ from one run to the next: the card and the processor round the last digits differently.
