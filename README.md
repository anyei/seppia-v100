# seppia-v100

**Run large language models fast on an old Tesla V100.**

The V100 is a strong card: 32 GB of very fast memory, cheap on the used market. But new inference engines have left it behind. This is a changed copy of [seppia](https://github.com/sfumato-ai/seppia), a fast engine for newer cards, made to run well on the V100.

> **Unofficial.** This project is not made or supported by Sfumato AI, the makers of seppia. Please report V100 problems here, not to them.

## What can it do?

All numbers were measured on **one** V100 PCIe 32 GB, limited to 200 W.

| Model | Good for | Writing speed | RAM it used |
|---|---|---|---|
| **Qwen4-35B-A3B** | the fastest one | **233 tokens/s**\* | 35 GB |
| **Qwen3.8-27B** | dense model, fits on the card | **110** | 35 GB |
| **NemoChonk-Nano-95B** | larger, still quick | **134** | 75 GB |
| **Qwen3.8-Flash-Next** | larger, long texts | **85 to 89** | 111 GB |
| **NemoChonk-Flash-422B** | very large | **41 to 48** | about 240 GB |
| **DeepSeek-V4.1-Flash-1214** | very large | **46** | about 280 GB, plus up to 32 GB of cache |

\* A token is a short word or a piece of a longer one.

All six also read pictures. The answers were compared with those of stock llama.cpp on the same files, and they are practically the same. Details: [Measurements](docs/v100/MEASUREMENTS.md).

## How can a 422B model run on a 32 GB card?

These large models are made of many small parts called *experts*. For each word, only a few of them work. seppia keeps the popular experts on the card and leaves the others in normal RAM, where the processor computes them. That is why the large models need a lot of RAM, and why RAM speed matters for them.

## What you need

- **A Tesla V100 with 32 GB.** The 16 GB version has not been tried.
- **Cooling.** V100 cards have no fan of their own. They need strong air flow from the case or an added fan.
- **Linux with Docker** and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **An NVIDIA driver that still supports the V100.** Tested with 580.173.02. The 580 series is the last one for this card.
- **A processor with AVX2** and enough RAM for the models that keep experts there (see the table).

## Quick start

**1. Build the image.** This compiles the engine. It takes one to two hours and up to 50 GB of RAM, but only once.

```bash
git clone -b v100 https://github.com/anyei/seppia-v100.git
cd seppia-v100
docker build -f deploy/v100/Dockerfile -t seppia-v100 .
```

**2. Download a model.** Qwen4 is a good first one (37 GB). The [model guide](docs/v100/MODELS.md) lists the files and the folders for every model.

**3. Put the files into `models/Qwen4-35B-A3B/` in this folder, the picture file into `models/Qwen4-35B-A3B/vision/`, and start.**

```bash
cd deploy/v100
docker compose -f compose.qwen4.yml up -d
docker compose -f compose.qwen4.yml logs -f
```

Models in another place, another port or another card? Copy `.env.example` to `.env` and change it there.

**4. Open `http://localhost:8003`** for the built-in chat page. While the model loads, the page shows how far it is.

Programs that speak the OpenAI or Anthropic API can use the same address, for example `http://localhost:8003/v1`.

> **Careful:** the compose files open the port to your whole network and set no password. Add `--api-key=...` to the command if others can reach the machine.

## Documents

| Document | What is in it |
|---|---|
| [Model guide](docs/v100/MODELS.md) | files to download, how to start each model, what the settings mean, which model to pick |
| [Measurements](docs/v100/MEASUREMENTS.md) | speed, quality and pictures for each model, and how they were measured |
| [How to build](docs/v100/BUILD.md) | with and without Docker, tests, common problems |
| [Technical overview](docs/v100/TECHNICAL.md) | what the V100 lacks, what was changed, how to add the next kernel or model |
| [Command reference](docs/CLI.md) | every option of the engine (from seppia) |

## Good to know

- **One model at a time.** Each one uses the whole card. With several V100s you can run one model on each ([how](docs/v100/MODELS.md#two-cards)). One model spread over several V100s does not work.
- **The first start is the slowest,** because the files come from the disk. A fast SSD helps a lot.
- **Long texts take time with the very large models.** NemoChonk-Flash needs at least 16 seconds for any new text above about 860 tokens.
- **Only the six models above were tried.** seppia knows others (Qwen3.6, Muse Glimmer, Inkling-2), but nobody has checked them on a V100 yet.
- **Young software.** seppia calls itself beta, and this is a changed copy of it.

## License

seppia is published under the **Business Source License 1.1**, and so is this copy: see [LICENSE](LICENSE). In short, and without replacing the license text:

- Testing and other non-production use is free for everyone.
- Production use is free for personal and non-commercial purposes, for non-commercial research at universities and non-profits, and for people and companies whose revenue, funding and budget are each under 1 million US dollars, counted together with affiliated companies.
- Others need a commercial license from ScrapeGraphAI Inc. So does running it for a third party above that limit, or offering it as a hosted model service that competes with theirs.
- On 2030-12-07 at the latest, this version becomes Apache 2.0.

Copyright of the original work: ScrapeGraphAI Inc. (d/b/a Sfumato AI). "seppia" is their name; it is used here only to say what this project is based on. The models have licenses of their own.

Based on seppia v0.8.5, commit [`3a77db58`](https://github.com/sfumato-ai/seppia/commit/3a77db58c7249f3f68fb41b94ffa66796f7ff283). The changes are listed in the [technical overview](docs/v100/TECHNICAL.md).
