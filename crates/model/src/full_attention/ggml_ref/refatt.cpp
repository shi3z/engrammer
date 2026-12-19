// TEST-ONLY reference for full_attention (not part of the engine build). Computes one Qwen4 full-attention layer
// (Q/K/V, per-head norms, IMRoPE, QSA indexer with pooled keys and ggml_top_k, sigmoid output gate, wo) with ggml's CPU
// graph ops, on weights dequantized to f32 by ggml's own to_float. Used by the REFATT-gated Rust test.
//
// build (from the repo root):
//   g++ -std=c++17 -O2 -I$LLAMA/ggml/include crates/model/src/full_attention/ggml_ref/refatt.cpp -L$LLAMA/build/bin -lggml -lggml-base -lggml-cpu -o refatt
// run: LD_LIBRARY_PATH=$LLAMA/build/bin ./refatt <dir> <T> <kpool> <top_k> <eps> <freq_base> <n_threads>
//
// <dir> holds raw GGUF tensor bytes wq wk wv wo iq ik (matrices, dims [in, out]) and qn kn iqn ikn (F32 norms),
// types.txt ("name ggml_type_id" per line), and x.f32 (T x 2048 f32). Writes y.f32 (T x 2048 f32) into <dir>.
// The indexer mask (which keys each query may see) is built on the host from the ggml top-k indices, as the
// reference does: pool visible iff its last position <= i, top min(visible, top_k/kpool), plus the incomplete tail.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static const int D = 2048, HD = 256, NH = 16, NKV = 2, IH = 4, ID = 128, NROT = 64;
static const int SECTIONS[4] = {11, 11, 10, 0};

static std::vector<uint8_t> read_bytes(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(3); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t) n);
    if (fread(v.data(), 1, v.size(), f) != v.size()) { fprintf(stderr, "short read %s\n", path.c_str()); exit(3); }
    fclose(f);
    return v;
}

// F32 tensor [ne0, ne1] holding the dequantized contents of a raw GGUF tensor of the given type.
static struct ggml_tensor * f32_from_raw(struct ggml_context * ctx, const std::string & path, enum ggml_type type,
                                         int64_t ne0, int64_t ne1) {
    std::vector<uint8_t> raw = read_bytes(path);
    struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    int64_t n = ne0 * ne1;
    if (type == GGML_TYPE_F32) {
        memcpy(t->data, raw.data(), n * sizeof(float));
    } else {
        const struct ggml_type_traits * tr = ggml_get_type_traits(type);
        if (!tr->to_float) { fprintf(stderr, "no to_float for type %d\n", (int) type); exit(3); }
        tr->to_float(raw.data(), (float *) t->data, n);
    }
    return t;
}

static struct ggml_tensor * f32_1d_from_raw(struct ggml_context * ctx, const std::string & path, int64_t n) {
    return f32_from_raw(ctx, path, GGML_TYPE_F32, n, 1);
}

static std::vector<float> read_f32(const std::string & path, size_t n) {
    std::vector<uint8_t> raw = read_bytes(path);
    if (raw.size() != n * sizeof(float)) { fprintf(stderr, "bad size %s\n", path.c_str()); exit(3); }
    std::vector<float> v(n);
    memcpy(v.data(), raw.data(), raw.size());
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage: refatt <dir> <T> <kpool> <top_k> <eps> <freq_base> <n_threads>\n"); return 2; }
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    const int kp = atoi(argv[3]);
    const int top_k = atoi(argv[4]);
    const float eps = (float) atof(argv[5]);
    const float fb = (float) atof(argv[6]);
    const int nth = atoi(argv[7]);
    if (kp <= 0 || T < kp) { fprintf(stderr, "need kpool > 0 and T >= kpool\n"); return 2; }
    const int nb = T / kp;
    const int budget = std::min(nb, top_k / kp);

    // tensor types from types.txt
    std::map<std::string, int> types;
    {
        FILE * f = fopen((dir + "/types.txt").c_str(), "r");
        if (!f) { fprintf(stderr, "no types.txt\n"); return 3; }
        char name[64]; int id;
        while (fscanf(f, "%63s %d", name, &id) == 2) types[name] = id;
        fclose(f);
    }
    auto ty = [&](const char * n) { return (enum ggml_type) types.at(n); };

    struct ggml_init_params ip = { (size_t) 1024 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    // weights (f32) and inputs
    struct ggml_tensor * wq = f32_from_raw(ctx, dir + "/wq.bin", ty("wq"), D, 2 * NH * HD);
    struct ggml_tensor * wk = f32_from_raw(ctx, dir + "/wk.bin", ty("wk"), D, NKV * HD);
    struct ggml_tensor * wv = f32_from_raw(ctx, dir + "/wv.bin", ty("wv"), D, NKV * HD);
    struct ggml_tensor * wo = f32_from_raw(ctx, dir + "/wo.bin", ty("wo"), NH * HD, D);
    struct ggml_tensor * iq = f32_from_raw(ctx, dir + "/iq.bin", ty("iq"), D, IH * ID);
    struct ggml_tensor * ik = f32_from_raw(ctx, dir + "/ik.bin", ty("ik"), D, ID);
    struct ggml_tensor * qn = f32_1d_from_raw(ctx, dir + "/qn.bin", HD);
    struct ggml_tensor * kn = f32_1d_from_raw(ctx, dir + "/kn.bin", HD);
    struct ggml_tensor * iqn = f32_1d_from_raw(ctx, dir + "/iqn.bin", ID);
    struct ggml_tensor * ikn = f32_1d_from_raw(ctx, dir + "/ikn.bin", ID);

    std::vector<float> xin = read_f32(dir + "/x.f32", (size_t) T * D);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    memcpy(x->data, xin.data(), xin.size() * sizeof(float));

    struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
    for (int k = 0; k < 4; ++k) for (int t = 0; t < T; ++t) ((int32_t *) pos->data)[k * T + t] = t;
    struct ggml_tensor * posb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * nb);
    for (int k = 0; k < 4; ++k) for (int b = 0; b < nb; ++b) ((int32_t *) posb->data)[k * nb + b] = b * kp;

    auto rope = [&](struct ggml_tensor * a, struct ggml_tensor * p) {
        return ggml_rope_multi(ctx, a, p, nullptr, NROT, (int *) SECTIONS, GGML_ROPE_TYPE_IMROPE, 0, fb, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    };

    // ---- projections
    struct ggml_tensor * qf = ggml_mul_mat(ctx, wq, x); // [2 * NH * HD, T]: per head [query | gate]
    struct ggml_tensor * Q = ggml_view_3d(ctx, qf, HD, NH, T, 2 * HD * sizeof(float), qf->nb[1], 0);
    struct ggml_tensor * G = ggml_view_3d(ctx, qf, HD, NH, T, 2 * HD * sizeof(float), qf->nb[1], HD * sizeof(float));
    Q = rope(ggml_mul(ctx, ggml_rms_norm(ctx, Q, eps), qn), pos);

    struct ggml_tensor * kf = ggml_mul_mat(ctx, wk, x);
    struct ggml_tensor * K = ggml_view_3d(ctx, kf, HD, NKV, T, HD * sizeof(float), kf->nb[1], 0);
    K = rope(ggml_mul(ctx, ggml_rms_norm(ctx, K, eps), kn), pos);

    struct ggml_tensor * vf = ggml_mul_mat(ctx, wv, x);
    struct ggml_tensor * V = ggml_cont(ctx, ggml_view_3d(ctx, vf, HD, NKV, T, HD * sizeof(float), vf->nb[1], 0));

    // ---- indexer: pooled raw keys (mean over kpool consecutive tokens), normed and roped at the block's first position
    struct ggml_tensor * raw = ggml_mul_mat(ctx, ik, x); // [ID, T]
    // complete blocks only: the first nb*kp tokens; an incomplete tail is never pooled
    struct ggml_tensor * rawc = ggml_cont(ctx, ggml_view_2d(ctx, raw, ID, nb * kp, raw->nb[1], 0));
    struct ggml_tensor * raw3 = ggml_reshape_3d(ctx, rawc, ID, kp, nb);
    struct ggml_tensor * psum = ggml_view_2d(ctx, raw3, ID, nb, raw3->nb[2], 0);
    for (int m = 1; m < kp; ++m) {
        psum = ggml_add(ctx, psum, ggml_view_2d(ctx, raw3, ID, nb, raw3->nb[2], m * raw3->nb[1]));
    }
    psum = ggml_cont(ctx, psum);
    psum = ggml_scale(ctx, psum, 1.0f / (float) kp);
    struct ggml_tensor * pooled = ggml_mul(ctx, ggml_rms_norm(ctx, psum, eps), ikn);
    pooled = ggml_reshape_3d(ctx, pooled, ID, 1, nb);
    pooled = rope(pooled, posb);

    struct ggml_tensor * iqf = ggml_mul_mat(ctx, iq, x); // [IH * ID, T]
    struct ggml_tensor * IQ = ggml_view_3d(ctx, iqf, ID, IH, T, ID * sizeof(float), iqf->nb[1], 0);
    IQ = rope(ggml_mul(ctx, ggml_rms_norm(ctx, IQ, eps), iqn), pos);

    struct ggml_tensor * wts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, IH, T);
    for (int64_t i = 0; i < (int64_t) IH * T; ++i) ((float *) wts->data)[i] = 1.0f / sqrtf((float) ID);
    // visibility of each pool for each query (0 or -inf), as in the reference's pool_mask
    struct ggml_tensor * pmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nb, T);
    for (int i = 0; i < T; ++i) for (int b = 0; b < nb; ++b) {
        bool vis = (b + 1) * kp - 1 <= i;
        ((ggml_fp16_t *) pmask->data)[i * nb + b] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
    }
    struct ggml_tensor * score = ggml_lightning_indexer(ctx, IQ, pooled, wts, pmask); // [nb, T]
    struct ggml_tensor * topk = ggml_top_k(ctx, score, budget);                       // I32 [budget, T]

    // phase 1: the selection
    struct ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, topk);
    ggml_graph_compute_with_ctx(ctx, g1, nth);

    // host mask over the T keys of each query: selected visible pools (all their positions) plus the incomplete tail
    struct ggml_tensor * amask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T); // [key, query]
    for (int i = 0; i < T; ++i) {
        std::vector<char> allow(T, 0);
        const int32_t * picks = ((int32_t *) topk->data) + (size_t) i * budget;
        for (int j = 0; j < budget; ++j) {
            int b = picks[j];
            if (b < 0 || b >= nb) continue;
            if (!((b + 1) * kp - 1 <= i)) continue; // invisible pool picked to fill the budget
            for (int m = b * kp; m < b * kp + kp; ++m) allow[m] = 1;
        }
        if ((i + 1) % kp != 0) {
            for (int m = (i / kp) * kp; m <= i; ++m) allow[m] = 1;
        }
        for (int j = 0; j < T; ++j) ((float *) amask->data)[(size_t) i * T + j] = allow[j] ? 0.0f : -INFINITY;
    }

    // ---- attention over the masked keys
    struct ggml_tensor * Q3 = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3)); // [HD, T, NH]
    struct ggml_tensor * K3 = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3)); // [HD, T, NKV]
    struct ggml_tensor * S = ggml_mul_mat(ctx, K3, Q3);                         // [T keys, T queries, NH]
    S = ggml_scale(ctx, S, 1.0f / sqrtf((float) HD));
    S = ggml_add(ctx, S, amask);
    struct ggml_tensor * P = ggml_soft_max(ctx, S);
    // ggml_permute(a, p0, p1, p2, p3): input axis i moves to output axis p_i. V [HD, NKV, T] -> VT [T, HD, NKV]
    struct ggml_tensor * VT = ggml_cont(ctx, ggml_permute(ctx, V, 1, 2, 0, 3)); // [T keys, HD, NKV]
    struct ggml_tensor * O = ggml_mul_mat(ctx, VT, P);                          // [HD, T queries, NH]
    O = ggml_cont(ctx, ggml_permute(ctx, O, 0, 2, 1, 3));                       // [HD, NH, T]
    struct ggml_tensor * gate = ggml_sigmoid(ctx, G);
    O = ggml_mul(ctx, O, gate);
    struct ggml_tensor * flat = ggml_reshape_2d(ctx, O, NH * HD, T);
    struct ggml_tensor * y = ggml_mul_mat(ctx, wo, flat); // [D, T]

    struct ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, y);
    ggml_graph_compute_with_ctx(ctx, g2, nth);

    std::vector<float> out((size_t) T * D);
    memcpy(out.data(), y->data, out.size() * sizeof(float));
    FILE * f = fopen((dir + "/y.f32").c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write y.f32\n"); return 3; }
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    ggml_free(ctx);
    return 0;
}
