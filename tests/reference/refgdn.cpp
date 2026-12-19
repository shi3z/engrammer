// TEST-ONLY reference for crates/model/src/linear_attention.rs: one qwen4exp linear attention block (zero initial state)
// computed with ggml's CPU graph: ggml_mul_mat on the GGUF weights, ggml_ssm_conv, ggml_gated_delta_net_ext,
// ggml_rms_norm / ggml_sigmoid for the gated norm. The graph follows llama.cpp src/models/qwen4exp.cpp,
// build_layer_attn_linear. Not an engine dependency.
//
// build (from the repo root):
//   g++ -std=c++17 -O2 -I$LLAMA/ggml/include tests/reference/refgdn.cpp -L$LLAMA/build/bin \
//       -lggml -lggml-base -lggml-cpu -o refgdn
// run:
//   LD_LIBRARY_PATH=$LLAMA/build/bin ./refgdn <layer> <T> <x.f32 [T*2048]> <y.f32> <state.f32> <conv.f32> <shard...>
// outputs (little-endian f32):
//   y.f32      [T][2048]  block output (before the residual)
//   state.f32  [32][128][128] final recurrent state, index h*128*128 + j*128 + i (i = key index, fastest)
//   conv.f32   [8192][3]  final conv history, index c*3 + k (k = 0 oldest pre-conv input)
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int64_t D = 2048, NK = 16, NV = 32, S = 128, K = 4;
static const int64_t KEY = NK * S, VAL = NV * S, CH = 2 * KEY + VAL, QKVZ = CH + VAL;

struct Shard {
    std::string path;
    gguf_context * g;
    ggml_context * ctx;
};
static std::vector<Shard> shards;
static float g_eps = 1e-6f;

static ggml_tensor * load(const char * name) {
    for (auto & s : shards) {
        ggml_tensor * t = ggml_get_tensor(s.ctx, name);
        if (!t) continue;
        int64_t id = gguf_find_tensor(s.g, name);
        size_t off = gguf_get_data_offset(s.g) + gguf_get_tensor_offset(s.g, id);
        size_t nb = ggml_nbytes(t);
        void * buf = malloc(nb);
        FILE * f = fopen(s.path.c_str(), "rb");
        if (!f || fseek(f, (long) off, SEEK_SET) != 0 || fread(buf, 1, nb, f) != nb) {
            fprintf(stderr, "read %s failed\n", name);
            exit(3);
        }
        fclose(f);
        t->data = buf;
        return t;
    }
    fprintf(stderr, "tensor %s not found\n", name);
    exit(3);
}

static std::vector<float> readf(const char * p, size_t n) {
    std::vector<float> v(n);
    FILE * f = fopen(p, "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "read %s\n", p); exit(3); }
    fclose(f);
    return v;
}

static void writef(const char * p, const float * v, size_t n) {
    FILE * f = fopen(p, "wb");
    fwrite(v, 4, n, f);
    fclose(f);
}

// build_gdn_l2_norm: rms_norm(x, eps/n) * 1/sqrt(n)  ==  x / sqrt(|x|^2 + eps)
static ggml_tensor * l2norm(ggml_context * c, ggml_tensor * x) {
    float n = (float) S;
    return ggml_scale(c, ggml_rms_norm(c, x, g_eps / n), 1.0f / sqrtf(n));
}

int main(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: refgdn <layer> <T> <x.f32> <y.f32> <state.f32> <conv.f32> <shard...>\n");
        return 2;
    }
    const int layer = atoi(argv[1]);
    const int64_t T = atoll(argv[2]);
    for (int i = 7; i < argc; ++i) {
        gguf_init_params ip = { /*no_alloc=*/true, /*ctx=*/nullptr };
        ggml_context * c = nullptr;
        ip.ctx = &c;
        gguf_context * g = gguf_init_from_file(argv[i], ip);
        if (!g) { fprintf(stderr, "cannot open %s\n", argv[i]); return 3; }
        shards.push_back({ argv[i], g, c });
    }
    {
        int64_t kid = gguf_find_key(shards[0].g, "qwen4exp.attention.layer_norm_rms_epsilon");
        if (kid >= 0) g_eps = gguf_get_val_f32(shards[0].g, kid);
    }

    char nm[128];
    auto L = [&](const char * suffix) {
        snprintf(nm, sizeof(nm), "blk.%d.%s", layer, suffix);
        return load(nm);
    };
    ggml_tensor * w_qkvz = L("attn_qkv_gate.weight");   // [2048, 12288] Q8_0
    ggml_tensor * w_ba   = L("ssm_beta_alpha.weight");  // [2048, 64] Q8_0: beta rows 0..31, alpha rows 32..63
    ggml_tensor * w_conv = L("ssm_conv1d.weight");      // [4, 8192] F32
    ggml_tensor * w_a    = L("ssm_a");                  // [32]
    ggml_tensor * w_dt   = L("ssm_dt.bias");            // [32]
    ggml_tensor * w_norm = L("ssm_norm.weight");        // [128]
    ggml_tensor * w_out  = L("ssm_out.weight");         // [4096, 2048] Q8_0

    std::vector<float> xin = readf(argv[3], (size_t) (T * D));

    ggml_init_params ip = { 512u * 1024 * 1024, nullptr, false };
    ggml_context * c = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(c);

    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T);
    memcpy(x->data, xin.data(), xin.size() * 4);

    // projections. REFGDN_F32=1 casts the Q8_0 weights to F32 first: ggml then skips the activation quantization
    // of its Q8_0 matmuls, which isolates the algebra from the quantization error (diagnostic only).
    const bool as_f32 = getenv("REFGDN_F32") != nullptr;
    auto W = [&](ggml_tensor * t) { return as_f32 ? ggml_cast(c, t, GGML_TYPE_F32) : t; };
    ggml_tensor * qkvz = ggml_mul_mat(c, W(w_qkvz), x);                    // [12288, T]
    ggml_tensor * ba   = ggml_mul_mat(c, W(w_ba), x);                      // [64, T]
    ggml_tensor * beta = ggml_sigmoid(c, ggml_view_2d(c, ba, NV, T, ba->nb[1], 0));
    ggml_tensor * alpha = ggml_view_2d(c, ba, NV, T, ba->nb[1], NV * sizeof(float));
    ggml_tensor * gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, w_dt)), w_a); // [32, T]
    beta = ggml_reshape_4d(c, beta, 1, NV, T, 1);
    gate = ggml_reshape_4d(c, gate, 1, NV, T, 1);

    // causal conv over [history(3) | qkv], then silu
    ggml_tensor * qkv = ggml_view_2d(c, qkvz, CH, T, qkvz->nb[1], 0);      // [8192, T]
    ggml_tensor * hist0 = ggml_new_tensor_2d(c, GGML_TYPE_F32, K - 1, CH);
    ggml_set_zero(hist0);
    ggml_tensor * conv_in = ggml_concat(c, hist0, ggml_transpose(c, qkv), 0); // [3 + T, 8192]
    ggml_tensor * conv = ggml_silu(c, ggml_ssm_conv(c, conv_in, w_conv));    // [8192, T]

    // q, k, v heads
    ggml_tensor * q = ggml_cont(c, ggml_view_3d(c, conv, S, NK, T, S * sizeof(float), conv->nb[1], 0));
    ggml_tensor * k = ggml_cont(c, ggml_view_3d(c, conv, S, NK, T, S * sizeof(float), conv->nb[1], KEY * sizeof(float)));
    ggml_tensor * v = ggml_cont(c, ggml_view_3d(c, conv, S, NV, T, S * sizeof(float), conv->nb[1], 2 * KEY * sizeof(float)));
    q = l2norm(c, q);
    k = l2norm(c, k);

    // gated delta net recurrence from a zero state
    ggml_tensor * s0 = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, NV, 1);
    ggml_set_zero(s0);
    ggml_tensor * res = ggml_gated_delta_net_ext(c, q, k, v, gate, beta, s0, nullptr, nullptr, nullptr, nullptr, false);
    // res: [VAL, T + S*1] : attention scores for the T tokens, then the final state [S, S, NV]
    ggml_tensor * o = ggml_cont(c, ggml_view_2d(c, res, VAL, T, res->nb[1], 0));
    o = ggml_reshape_3d(c, o, S, NV, T);

    // gated norm: rmsnorm(o) * ssm_norm * sigmoid(z)
    ggml_tensor * z = ggml_cont(c, ggml_view_2d(c, qkvz, VAL, T, qkvz->nb[1], CH * sizeof(float)));
    z = ggml_reshape_3d(c, z, S, NV, T);
    ggml_tensor * on = ggml_mul(c, ggml_rms_norm(c, o, g_eps), w_norm);
    ggml_tensor * gated = ggml_mul(c, on, ggml_sigmoid(c, z));
    ggml_tensor * fin = ggml_reshape_2d(c, ggml_cont(c, gated), VAL, T);
    ggml_tensor * y = ggml_mul_mat(c, W(w_out), fin);                          // [2048, T]

    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, res);
    ggml_build_forward_expand(gf, conv_in);
    if (ggml_graph_compute_with_ctx(c, gf, 4) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        return 4;
    }

    writef(argv[4], (const float *) y->data, (size_t) (T * D));

    const float * rd = (const float *) res->data;
    writef(argv[5], rd + T * VAL, (size_t) (NV * S * S));

    // conv history: last K-1 columns of conv_in ([3 + T, 8192], column t of channel c at t + c*(3+T))
    std::vector<float> conv_state((size_t) (CH * (K - 1)));
    const float * ci = (const float *) conv_in->data;
    for (int64_t cc = 0; cc < CH; ++cc)
        for (int64_t kk = 0; kk < K - 1; ++kk)
            conv_state[(size_t) (cc * (K - 1) + kk)] = ci[(T + kk) + cc * (T + K - 1)];
    writef(argv[6], conv_state.data(), conv_state.size());

    for (auto & s : shards) gguf_free(s.g);
    ggml_free(c);
    return 0;
}
