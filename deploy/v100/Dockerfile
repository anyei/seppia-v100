# seppia-v100 from source. CUDA 12.8 is the last line that can build for the V100 (sm_70); CUDA 13 cannot.
# From the top folder of the repository: docker build -f deploy/v100/Dockerfile -t seppia-v100 .
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
    && cmake --build build/sm70 --target seppia -j "$(nproc)"

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/sm70/seppia /usr/local/bin/seppia
COPY LICENSE THIRD_PARTY_NOTICES.txt /usr/share/doc/seppia-v100/
LABEL org.opencontainers.image.licenses="BUSL-1.1"
EXPOSE 8003
ENTRYPOINT ["/usr/local/bin/seppia", "serve"]
