// Checks the MMA, ldmatrix, movmatrix, cp.async and bf16 SIMD helpers against CPU references. On sm_80+ it checks the
// hardware instructions; below sm_80 it checks the software replacements in kernels/common/sm70.cuh.
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace sk = seppia::kernels;

namespace {

constexpr int k_words = 1024;
constexpr int k_out = 64;  // u32 per lane

struct alignas(16) Smem {
    uint32_t w[256];
    uint32_t c[32 * 12];
};

// Row r of matrix i starts at word (i * 8 + r) * 4 of the input.
__global__ void probe_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
    extern __shared__ __align__(16) char raw[];
    auto& s = *reinterpret_cast<Smem*>(raw);
    const int lane = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sk::cp_async16(&s.w[(i * 32 + lane) * 4], in + (i * 32 + lane) * 4);
    }
    const int nb = (lane % 5) * 4;
    sk::cp_async16(&s.c[lane * 12], in + lane * 4, nb > 16 ? 16 : nb);
    sk::cp_async8(&s.c[lane * 12 + 4], in + lane * 4);
    sk::cp_async4(&s.c[lane * 12 + 6], in + lane * 4 + 1);
    sk::cp_async4_z(&s.c[lane * 12 + 7], in + lane * 4 + 1, (lane & 1) != 0);
    sk::cp_async_ca16(&s.c[lane * 12 + 8], in + lane * 4);
    sk::cp_async_commit();
    sk::cp_async_wait<0>();
    __syncthreads();

    uint32_t o[k_out] = {};
    const int g = lane >> 2, t = lane & 3;
    uint32_t r2[2], r4[4], rt[4];
    sk::ldmatrix_x2(r2, &s.w[(lane & 15) * 4]);
    sk::ldmatrix_x4(r4, &s.w[lane * 4]);
    sk::ldmatrix_x4_trans(rt, &s.w[lane * 4]);
    for (int i = 0; i < 2; ++i) o[i] = r2[i];
    for (int i = 0; i < 4; ++i) o[2 + i] = r4[i];
    for (int i = 0; i < 4; ++i) o[6 + i] = rt[i];
    o[10] = sk::movmatrix_x1(in[lane]);

    // A: 16 rows x 8 words at in[256]; B: 8 columns x 8 words at in[384].
    auto frag = [&](int base, uint32_t(&a)[4], uint32_t(&b)[2]) {
        a[0] = in[base + g * 8 + t];
        a[1] = in[base + (g + 8) * 8 + t];
        a[2] = in[base + g * 8 + t + 4];
        a[3] = in[base + (g + 8) * 8 + t + 4];
        b[0] = in[base + 128 + g * 8 + t];
        b[1] = in[base + 128 + g * 8 + t + 4];
    };
    uint32_t a[4], b[2];
    int32_t di[4] = {1, 2, 3, 4};
    frag(256, a, b);
    sk::mma_m16n8k32_s8(di, a, b);
    for (int i = 0; i < 4; ++i) o[11 + i] = static_cast<uint32_t>(di[i]);
    float df[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    frag(512, a, b);
    sk::mma_m16n8k16_f16(df, a, b);
    for (int i = 0; i < 4; ++i) o[15 + i] = __float_as_uint(df[i]);
    float db[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    frag(768, a, b);
    sk::mma_m16n8k16_bf16(db, a, b);
    for (int i = 0; i < 4; ++i) o[19 + i] = __float_as_uint(db[i]);
    for (int i = 0; i < 12; ++i) o[23 + i] = s.c[lane * 12 + i];
    o[35] = sk::i8_sm_lo_to_bf16x2(in[lane]);
    for (int k = 0; k < 4; ++k) {  // every E4M3 byte pair (b, b ^ 0x80)
        const uint32_t v = static_cast<uint32_t>(lane + 32 * k);
        o[36 + k] = sk::fp8x::e4m3x2_to_bf16x2_sw(v | ((v ^ 0x80u) << 8));
    }
#if SEPPIA_SM70_SHIMS
    // The instructions behind these are only wrapped inside single kernels, so check the replacements themselves.
    int32_t dx[4] = {1, 2, 3, 4};
    frag(256, a, b);
    sk::sm70::mma_m16n8<sk::sm70::DotXorPopc>(dx, a, b[0], b[1]);
    for (int i = 0; i < 4; ++i) o[40 + i] = static_cast<uint32_t>(dx[i]);
    float dt[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    frag(768, a, b);
    sk::sm70::mma_m16n8<sk::sm70::DotF32>(dt, a, b[0], b[1]);
    for (int i = 0; i < 4; ++i) o[44 + i] = __float_as_uint(dt[i]);
    o[48] = sk::sm70::f32_to_tf32_rna(__uint_as_float(in[lane]));
    o[49] = sk::sm70::fma_bf16x2(in[768 + lane], in[800 + lane], in[832 + lane]);
    o[50] = 1u;
#endif
    for (int i = 0; i < k_out; ++i) out[lane * k_out + i] = o[i];
}

int g_fail = 0;
void expect_bits(const char* what, int lane, int i, uint32_t got, uint32_t want) {
    if (got == want) return;
    if (++g_fail <= 20) std::printf("FAIL %s lane %d [%d]: got %08x want %08x\n", what, lane, i, got, want);
}
void expect_near(const char* what, int lane, int i, uint32_t got, double want, double mag) {
    float f;
    std::memcpy(&f, &got, 4);
    if (std::fabs(f - want) <= mag * 1e-6) return;
    if (++g_fail <= 20) std::printf("FAIL %s lane %d [%d]: got %.9g want %.9g\n", what, lane, i, f, want);
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}
double bf16_to(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double f16_to(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return (h & 0x8000) ? -v : v;
}
uint16_t half(const uint32_t* w, int i) { return static_cast<uint16_t>(w[i >> 1] >> (16 * (i & 1))); }
int s8(const uint32_t* w, int i) { return static_cast<int8_t>(w[i >> 2] >> (8 * (i & 3))); }
double e4m3_to(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
    return (b & 0x80) ? -v : v;
}

void check(const std::vector<uint32_t>& in, const std::vector<uint32_t>& out) {
    for (int l = 0; l < 32; ++l) {
        const uint32_t* o = &out[static_cast<std::size_t>(l) * k_out];
        const int g = l >> 2, t = l & 3;
        for (int i = 0; i < 2; ++i) expect_bits("ldmatrix_x2", l, i, o[i], in[(i * 8 + g) * 4 + t]);
        for (int i = 0; i < 4; ++i) {
            expect_bits("ldmatrix_x4", l, i, o[2 + i], in[(i * 8 + g) * 4 + t]);
            const uint32_t lo = half(&in[(i * 8 + 2 * t) * 4], g), hi = half(&in[(i * 8 + 2 * t + 1) * 4], g);
            expect_bits("ldmatrix_x4_trans", l, i, o[6 + i], lo | (hi << 16));
        }
        const uint32_t mlo = half(&in[(2 * t) * 4], g), mhi = half(&in[(2 * t + 1) * 4], g);
        expect_bits("movmatrix", l, 0, o[10], mlo | (mhi << 16));
        for (int i = 0; i < 4; ++i) {
            const int row = g + (i >= 2 ? 8 : 0), col = 2 * t + (i & 1);
            int si = i + 1;
            for (int k = 0; k < 32; ++k) si += s8(&in[256 + row * 8], k) * s8(&in[384 + col * 8], k);
            expect_bits("mma_s8", l, i, o[11 + i], static_cast<uint32_t>(si));
            double f = 0.5, fm = 0.5, b = 0.5, bm = 0.5;
            for (int k = 0; k < 16; ++k) {
                const double p = f16_to(half(&in[512 + row * 8], k)) * f16_to(half(&in[640 + col * 8], k));
                const double q = bf16_to(half(&in[768 + row * 8], k)) * bf16_to(half(&in[896 + col * 8], k));
                f += p, fm += std::fabs(p), b += q, bm += std::fabs(q);
            }
            expect_near("mma_f16", l, i, o[15 + i], f, fm);
            expect_near("mma_bf16", l, i, o[19 + i], b, bm);
        }
        const uint32_t* src = &in[l * 4];
        for (int i = 0; i < 4; ++i) expect_bits("cp16_bytes", l, i, o[23 + i], i < l % 5 ? src[i] : 0u);
        for (int i = 0; i < 2; ++i) expect_bits("cp8", l, i, o[27 + i], src[i]);
        expect_bits("cp4", l, 0, o[29], src[1]);
        expect_bits("cp4_z", l, 0, o[30], (l & 1) ? src[1] : 0u);
        for (int i = 0; i < 4; ++i) expect_bits("cp_ca16", l, i, o[31 + i], src[i]);
        for (int h = 0; h < 2; ++h) {
            const uint16_t x = half(&in[l], h);
            const double v = std::ldexp(x & 0x7F, -6) * ((x & 0x8000) ? -1 : 1);
            expect_bits("i8_sm_lo_to_bf16", l, h, half(&o[35], h), bf16_of(static_cast<float>(v)));
        }
        for (int k = 0; k < 4; ++k) {
            const int v = l + 32 * k;
            for (int h = 0; h < 2; ++h) {
                const int byte = h ? (v ^ 0x80) : v;
                const uint16_t want = (byte & 0x7F) == 0x7F ? static_cast<uint16_t>((byte & 0x80) ? 0xFFFF : 0x7FFF)
                                                             : bf16_of(static_cast<float>(e4m3_to(byte)));
                expect_bits("e4m3_to_bf16", l, byte, half(&o[36 + k], h), want);
            }
        }
        if (o[50] == 0u) continue;
        for (int i = 0; i < 4; ++i) {
            const int row = g + (i >= 2 ? 8 : 0), col = 2 * t + (i & 1);
            int bits = i + 1;
            double f = 0.5, fm = 0.5;
            for (int k = 0; k < 8; ++k) {
                bits += __builtin_popcount(in[256 + row * 8 + k] ^ in[384 + col * 8 + k]);
                float p, q;
                std::memcpy(&p, &in[768 + row * 8 + k], 4);
                std::memcpy(&q, &in[896 + col * 8 + k], 4);
                f += static_cast<double>(p) * q, fm += std::fabs(static_cast<double>(p) * q);
            }
            expect_bits("mma_b1", l, i, o[40 + i], static_cast<uint32_t>(bits));
            expect_near("mma_tf32", l, i, o[44 + i], f, fm);
        }
        const uint32_t u = in[l];  // tf32 keeps 10 mantissa bits; ties go away from zero
        if ((u & 0x7F800000u) != 0x7F800000u) {
            const uint32_t down = u & 0xFFFFE000u;
            expect_bits("tf32_rna", l, 0, o[48], (u & 0x1FFFu) >= 0x1000u ? down + 0x2000u : down);
        }
        for (int h = 0; h < 2; ++h) {
            const double v = bf16_to(half(&in[768 + l], h)) * bf16_to(half(&in[800 + l], h)) + bf16_to(half(&in[832 + l], h));
            // Half a unit in the last place, plus the f32 step in between.
            const double got = bf16_to(half(&o[49], h));
            const double ulp = std::ldexp(1.0, std::max(std::ilogb(v == 0.0 ? 1e-30 : v), -126) - 7);
            if (!(std::fabs(got - v) <= ulp * 0.50001) && ++g_fail <= 20) std::printf("FAIL fma_bf16 lane %d: %.9g want %.9g\n", l, got, v);
        }
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    uint32_t *d_in = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_in, k_words * 4) != cudaSuccess || cudaMalloc(&d_out, 32 * k_out * 4) != cudaSuccess) return 1;
    constexpr int k_rounds = 200;
    for (int r = 0; r < k_rounds; ++r) {
        std::vector<uint32_t> in(k_words), out(32 * k_out);
        for (auto& v : in) v = rng();
        for (int i = 512; i < 768; ++i) {  // finite FP16, exponent <= 17
            in[i] = 0;
            for (int h = 0; h < 2; ++h) in[i] |= ((rng() & 0x83FFu) | ((rng() % 18u) << 10)) << (16 * h);
        }
        for (int i = 768; i < 1024; ++i) in[i] = bf16_of(nd(rng)) | (static_cast<uint32_t>(bf16_of(nd(rng))) << 16);
        cudaMemcpy(d_in, in.data(), k_words * 4, cudaMemcpyHostToDevice);
        probe_kernel<<<1, 32, sizeof(Smem)>>>(d_in, d_out);
        if (cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL launch: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        check(in, out);
    }
    std::printf("%s: %d failures over %d rounds\n", g_fail ? "FAIL" : "PASS", g_fail, k_rounds);
    return g_fail ? 1 : 0;
}
