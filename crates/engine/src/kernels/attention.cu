// FluxForge – eigene CUDA-Kernel für die Attention (zur Laufzeit per NVRTC übersetzt).
//
// Bewusst ohne #include: NVRTC findet auf Anwender-PCs nicht immer die CUDA-Header.
// f16-Daten werden als unsigned short behandelt und per PTX umgewandelt.
//
// 1. ff_softmax_f16:   Zeilen-Softmax in-place, ein Block pro Zeile, Werte in Registern
//                      (1× lesen, 1× schreiben statt 3×/2× wie candle).
// 2. ff_flash_attn_d128: Flash-Attention (FA2-Schema) für Kopfdimension 128 mit
//                      Tensor-Core-mma (m16n8k16, f16 × f16 → f32), ohne Maske.
//                      Die N×N-Matrix wird nie in den Speicher geschrieben.

#define NEG_INF __int_as_float(0xff800000)

// 16-Byte-Vektor (eigene Definition, damit keine CUDA-Header nötig sind).
struct __attribute__((aligned(16))) U4 {
    unsigned int x, y, z, w;
};

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Zwei floats → f16x2 (lo in den unteren 16 Bit = niedrigere Spalte).
__device__ __forceinline__ unsigned int pack2(float lo, float hi) {
    return (unsigned int)f2h(lo) | ((unsigned int)f2h(hi) << 16);
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

#define SM_THREADS 256
#define SM_MAXV 16 // f16-Paare pro Thread → bis 256·16·2 = 8192 Spalten

__device__ __forceinline__ float block_reduce(float v, bool is_max, float* sh) {
    for (int o = 16; o > 0; o >>= 1) {
        float w = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (lane < (SM_THREADS >> 5)) ? sh[lane] : (is_max ? NEG_INF : 0.f);
    for (int o = 16; o > 0; o >>= 1) {
        float w = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    __syncthreads();
    return v;
}

extern "C" __global__ void ff_softmax_f16(unsigned short* x, int ncols) {
    __shared__ float sh[32];
    unsigned int* row = (unsigned int*)(x + (size_t)blockIdx.x * ncols);
    const int n2 = ncols >> 1;
    float a[SM_MAXV], b[SM_MAXV];
    float m = NEG_INF;
#pragma unroll
    for (int i = 0; i < SM_MAXV; i++) {
        const int c = threadIdx.x + i * SM_THREADS;
        if (c < n2) {
            const unsigned int u = row[c];
            a[i] = h2f((unsigned short)(u & 0xffff));
            b[i] = h2f((unsigned short)(u >> 16));
            m = fmaxf(m, fmaxf(a[i], b[i]));
        }
    }
    m = block_reduce(m, true, sh);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < SM_MAXV; i++) {
        const int c = threadIdx.x + i * SM_THREADS;
        if (c < n2) {
            a[i] = __expf(a[i] - m);
            b[i] = __expf(b[i] - m);
            s += a[i] + b[i];
        }
    }
    s = block_reduce(s, false, sh);
    const float inv = 1.f / s;
#pragma unroll
    for (int i = 0; i < SM_MAXV; i++) {
        const int c = threadIdx.x + i * SM_THREADS;
        if (c < n2) row[c] = pack2(a[i] * inv, b[i] * inv);
    }
}

// ---------------------------------------------------------------------------
// Flash-Attention, D = 128
// ---------------------------------------------------------------------------
//
// Gitter: (ceil(N/64), B·H), Block: 128 Threads = 4 Warps, jeder Warp 16 Query-Zeilen.
// Pro Schleifendurchlauf 64 Keys/Values im Shared Memory.
// q ist bereits mit 1/sqrt(D) skaliert. Layout: (B·H, N, 128), zusammenhängend.
//
// Fragment-Layout mma.m16n8k16 (g = lane/4, t = lane%4):
//   A (16×16): a0=(g, 2t..2t+1) a1=(g+8, 2t..) a2=(g, 2t+8..) a3=(g+8, 2t+8..)
//   B (16×8):  b0=(k 2t..2t+1, n g)  b1=(k 2t+8..2t+9, n g)
//   C (16×8):  c0,c1=(g, 2t..2t+1)   c2,c3=(g+8, 2t..2t+1)

#define FA_D 128
#define FA_BR 64
#define FA_BC 64
#define FA_STRIDE (FA_D + 8) // Padding gegen Bank-Konflikte

__device__ __forceinline__ void mma16816(float* c, const unsigned int* a, unsigned int b0,
                                         unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128)
    ff_flash_attn_d128(const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
                       const unsigned short* __restrict__ v, unsigned short* __restrict__ o,
                       int n) {
    __shared__ __attribute__((aligned(16))) unsigned short ks[FA_BC * FA_STRIDE];
    __shared__ __attribute__((aligned(16))) unsigned short vs[FA_BC * FA_STRIDE];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const size_t head = (size_t)blockIdx.y * n * FA_D;
    const int q0 = blockIdx.x * FA_BR + warp * 16;
    const int r0 = q0 + g, r1 = q0 + g + 8;

    // Q-Fragmente (16 Zeilen × 128) direkt aus dem globalen Speicher in Register.
    unsigned int qa[8][4];
#pragma unroll
    for (int s = 0; s < 8; s++) {
        const int c = s * 16 + 2 * t;
        qa[s][0] = r0 < n ? *(const unsigned int*)(q + head + (size_t)r0 * FA_D + c) : 0u;
        qa[s][1] = r1 < n ? *(const unsigned int*)(q + head + (size_t)r1 * FA_D + c) : 0u;
        qa[s][2] = r0 < n ? *(const unsigned int*)(q + head + (size_t)r0 * FA_D + c + 8) : 0u;
        qa[s][3] = r1 < n ? *(const unsigned int*)(q + head + (size_t)r1 * FA_D + c + 8) : 0u;
    }

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;

    for (int kb = 0; kb < n; kb += FA_BC) {
        // K- und V-Block laden (16-Byte-Vektoren, Zeilen jenseits von n mit 0).
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int idx = threadIdx.x + i * 128; // 0..1023, je 8 Halbwörter
            const int row = idx >> 4, col = (idx & 15) * 8;
            U4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kb + row < n) {
                kv = *(const U4*)(k + head + (size_t)(kb + row) * FA_D + col);
                vv = *(const U4*)(v + head + (size_t)(kb + row) * FA_D + col);
            }
            *(U4*)(ks + row * FA_STRIDE + col) = kv;
            *(U4*)(vs + row * FA_STRIDE + col) = vv;
        }
        __syncthreads();

        // S = Q · Kᵀ  (16 × 64 je Warp)
        float sc[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const unsigned short* kr = ks + (j * 8 + g) * FA_STRIDE + 2 * t;
#pragma unroll
            for (int s = 0; s < 8; s++) {
                const unsigned int b0 = *(const unsigned int*)(kr + s * 16);
                const unsigned int b1 = *(const unsigned int*)(kr + s * 16 + 8);
                mma16816(sc[j], qa[s], b0, b1);
            }
        }
        // Keys jenseits von n ausblenden.
        if (kb + FA_BC > n) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int c = kb + j * 8 + 2 * t;
                if (c >= n) sc[j][0] = sc[j][2] = NEG_INF;
                if (c + 1 >= n) sc[j][1] = sc[j][3] = NEG_INF;
            }
        }

        // Online-Softmax: Zeilenmaximum über die 4 Threads einer Gruppe.
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
            mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float f0 = __expf(m0 - mx0), f1 = __expf(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            sc[j][0] = __expf(sc[j][0] - m0);
            sc[j][1] = __expf(sc[j][1] - m0);
            sc[j][2] = __expf(sc[j][2] - m1);
            sc[j][3] = __expf(sc[j][3] - m1);
            s0 += sc[j][0] + sc[j][1];
            s1 += sc[j][2] + sc[j][3];
        }
        l0 = l0 * f0 + s0; // Teilsummen je Thread; Gruppen-Summe erst am Ende
        l1 = l1 * f1 + s1;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            acc[j][0] *= f0;
            acc[j][1] *= f0;
            acc[j][2] *= f1;
            acc[j][3] *= f1;
        }

        // O += P · V   (P aus den S-Akkumulatoren, V zeilenweise aus dem Shared Memory)
#pragma unroll
        for (int s = 0; s < 4; s++) {
            unsigned int pa[4];
            pa[0] = pack2(sc[2 * s][0], sc[2 * s][1]);
            pa[1] = pack2(sc[2 * s][2], sc[2 * s][3]);
            pa[2] = pack2(sc[2 * s + 1][0], sc[2 * s + 1][1]);
            pa[3] = pack2(sc[2 * s + 1][2], sc[2 * s + 1][3]);
            const unsigned short* vr = vs + (s * 16 + 2 * t) * FA_STRIDE + g;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const unsigned short* p = vr + j * 8;
                const unsigned int b0 =
                    (unsigned int)p[0] | ((unsigned int)p[FA_STRIDE] << 16);
                const unsigned int b1 =
                    (unsigned int)p[8 * FA_STRIDE] | ((unsigned int)p[9 * FA_STRIDE] << 16);
                mma16816(acc[j], pa, b0, b1);
            }
        }
    }

    // Zeilensummen der Gruppe zusammenführen, normieren, schreiben.
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int c = j * 8 + 2 * t;
        if (r0 < n) *(unsigned int*)(o + head + (size_t)r0 * FA_D + c) = pack2(acc[j][0] * i0, acc[j][1] * i0);
        if (r1 < n) *(unsigned int*)(o + head + (size_t)r1 * FA_D + c) = pack2(acc[j][2] * i1, acc[j][3] * i1);
    }
}
