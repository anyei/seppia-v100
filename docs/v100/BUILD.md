# How to build

The V100 belongs to NVIDIA's Volta generation, called `sm_70` in CUDA. **CUDA 12.8 is what you need.** CUDA 13 can no longer build for this card.

| Needed | Tested |
|---|---|
| CUDA toolkit 12.x with `sm_70` | 12.8.1 |
| C++20 compiler | GCC 13.3 |
| CMake 3.28 or newer, Ninja, git, pkg-config | CMake 3.28.3 |
| NVIDIA driver, only to run it | 580.173.02 |

You can build on a machine without a graphics card.

## With Docker (recommended)

From the top folder of the repository:

```bash
docker build -f deploy/v100/Dockerfile -t seppia-v100 .
```

**Give it time and memory.** The build took 1 hour 48 minutes here, on 24 processor cores that were partly busy with other work, and about 50 GB of RAM. The first 460 of 518 steps took 20 minutes; the rest is a handful of files that keep one core busy for up to an hour or more each, so it is normal that it seems to stand still near the end. The build folder takes 4 GB, the finished program 1.3 GB, and the image about 4 GB. That build ran the same steps as the Dockerfile in the same base image, but not through `docker build` itself.

If you have built `build/sm70/seppia` already (see below, same toolkit), pack it without compiling again:

```bash
docker build -f deploy/v100/Dockerfile.prebuilt -t seppia-v100 .
```

## Without Docker

On Ubuntu 24.04 with the CUDA 12.8 toolkit installed:

```bash
sudo apt-get install -y build-essential cmake ninja-build git pkg-config
cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/sm70 --target seppia -j "$(nproc)"
./build/sm70/seppia doctor
```

`doctor` shows the card and what the engine thinks of it. Then start a server:

```bash
./build/sm70/seppia serve models/Qwen4-35B-A3B --port 8003 --quant kv=int8
```

The compose files in `deploy/v100` show the tested settings for each model; the lines under `command:` are the same options.

For models with experts in RAM, two things that Docker does for you need care:
- `ulimit -l unlimited`, so that the engine can lock RAM for the card.
- On a machine with two processors, the right to place memory (`CAP_SYS_NICE`), for example `sudo setcap cap_sys_nice+ep build/sm70/seppia`.

## Working on the code

- `ccache` saves much time when you build again: add `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache` to the first `cmake` line.
- There is a preset for this card, which also builds the tests: `cmake --preset sm70`, then `cmake --build --preset sm70 --target <name>`.
- Keep the build in `build/sm70`.

### Tests

```bash
cmake --preset sm70 && cmake --build --preset sm70
ctest --test-dir build/sm70 -L cpu --output-on-failure      # no card needed
ctest --test-dir build/sm70 -L l0 --output-on-failure       # kernels, needs the V100
```

Test programs are large (0.4 to 1.3 GB each), so check your disk space or build only the ones you need.

These tests are known to fail on a V100. They belong to parts that no supported model uses, or they test something newer cards do differently:

`kernels_attn_prefill`, `kernels_attn_decode`, `kernels_attn_seal`, `kernels_attn_lb`, `kernels_bitlock`, `kernels_paged_attn`, `kv_all12_matrix`, `qwen4_mtp_batch`, `test_model_contract`

A test that measures free memory can fail when several tests share the card. Run it again alone.

## Common problems

| What you see | Why, and what to do |
|---|---|
| `Unsupported gpu architecture 'compute_70'` | the toolkit is CUDA 13. Install 12.8 |
| the build is stopped, or the machine runs out of memory | too many compilers at once. Use a smaller number: `-j 8` |
| `requested drafter unavailable` | a drafter option without its drafter. Remove `--draft-tokens` and `SEPPIA_MIN_CONFIDENCE` too when you switch the drafter off |
| `not enough free RAM for the experts` | the model needs more RAM than is free. See the [model guide](MODELS.md) |
| the card is not found in Docker | the NVIDIA Container Toolkit is missing, or the driver is newer than the 580 series and no longer knows the V100 |
| `cannot bind`, or Docker says `port is already allocated` | another program uses the port. With Docker change `PORT` in `deploy/v100/.env`, without it `--port` |
| the card gets slower after some minutes | heat. The V100 has no fan of its own: check `nvidia-smi` for temperature and clock |
