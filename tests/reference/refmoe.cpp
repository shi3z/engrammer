// TEST-ONLY reference for crates/model/src/moe.rs, computed with ggml's CPU graph API (not an engine dependency).
// Mirrors llama.cpp qwen4exp build_layer_ffn + build_moe_ffn (softmax gating over all experts, top-k,
// renormalise, SwiGLU experts, sigmoid-gated shared expert).
//
// build:  g++ -O2 -std=c++17 -I<llama.cpp>/ggml/include tests/reference/refmoe.cpp -o refmoe
//           -L<llama.cpp>/build/bin -Wl,-rpath,<llama.cpp>/build/bin -lggml -lggml-base -lggml-cpu
// usage:  refmoe <shard1.gguf> <shard2.gguf> <layer> <x.f32> <n_tok> <out.bin>
// x.f32: n_tok * 2048 little-endian f32.
// out.bin, per token: logits[256] f32 | ids[8] i32 | weights[8] f32 | routed[2048] f32 | out[2048] f32
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int64_t N_EMBD = 2048, N_FF = 512, N_EXP = 256, N_USED = 8;

// tensor sources: shard file, absolute byte offset, size
struct Src {
    std::string path;
    size_t off;
    size_t size;
};

static bool find_src(const char * shards[2], const std::string & name, Src & src, enum ggml_type & type) {
    for (int s = 0; s < 2; ++s) {
        struct gguf_init_params ip = { /*no_alloc=*/true, /*ctx=*/nullptr };
        struct gguf_context * g = gguf_init_from_file(shards[s], ip);
        if (!g) { fprintf(stderr, "cannot open %s\n", shards[s]); exit(3); }
        int64_t id = gguf_find_tensor(g, name.c_str());
        if (id >= 0) {
            src.path = shards[s];
            src.off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
            src.size = gguf_get_tensor_size(g, id);
            type = gguf_get_tensor_type(g, id);
            gguf_free(g);
            return true;
        }
        gguf_free(g);
    }
    return false;
}

// read a tensor with the given dims into a freshly allocated ggml tensor of ggml context ctx
static struct ggml_tensor * load_tensor(struct ggml_context * ctx, const char * shards[2], const std::string & name,
                                        int n_dims, int64_t ne0, int64_t ne1, int64_t ne2) {
    Src src; enum ggml_type type;
    if (!find_src(shards, name, src, type)) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(3); }
    struct ggml_tensor * t = nullptr;
    if (n_dims == 1) t = ggml_new_tensor_1d(ctx, type, ne0);
    else if (n_dims == 2) t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
    else t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    size_t want = ggml_nbytes(t);
    if (want != src.size) { fprintf(stderr, "%s: size %zu, expected %zu\n", name.c_str(), src.size, want); exit(3); }
    FILE * f = fopen(src.path.c_str(), "rb");
    if (!f || fseek(f, (long) src.off, SEEK_SET) != 0 || fread(t->data, 1, want, f) != want) {
        fprintf(stderr, "read failed: %s\n", name.c_str()); exit(3);
    }
    fclose(f);
    ggml_set_name(t, name.c_str());
    return t;
}

static std::vector<float> readf(const char * p, size_t n) {
    std::vector<float> v(n);
    FILE * f = fopen(p, "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "read %s\n", p); exit(3); }
    fclose(f);
    return v;
}

int main(int argc, char ** argv) {
    if (argc != 7) { fprintf(stderr, "usage: refmoe <shard1> <shard2> <layer> <x.f32> <n_tok> <out.bin>\n"); return 2; }
    const char * shards[2] = { argv[1], argv[2] };
    const int layer = atoi(argv[3]);
    const int n_tok = atoi(argv[5]);
    const char * outp = argv[6];
    std::vector<float> xs = readf(argv[4], (size_t) n_tok * N_EMBD);

    auto TNAME = [layer](const char * s) { return "blk." + std::to_string(layer) + "." + s; };

    // weights live in a context that owns their memory (~0.5 GB for one layer); graph temporaries go in the same context
    struct ggml_init_params ip = { /*mem_size=*/ (size_t) 1400 * 1024 * 1024, /*mem_buffer=*/nullptr, /*no_alloc=*/false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return 3; }

    struct ggml_tensor * router   = load_tensor(ctx, shards, TNAME("ffn_gate_inp.weight"), 2, N_EMBD, N_EXP, 0);
    struct ggml_tensor * gate_e   = load_tensor(ctx, shards, TNAME("ffn_gate_exps.weight"), 3, N_EMBD, N_FF, N_EXP);
    struct ggml_tensor * up_e     = load_tensor(ctx, shards, TNAME("ffn_up_exps.weight"), 3, N_EMBD, N_FF, N_EXP);
    struct ggml_tensor * down_e   = load_tensor(ctx, shards, TNAME("ffn_down_exps.weight"), 3, N_FF, N_EMBD, N_EXP);
    struct ggml_tensor * gate_inp_sh = load_tensor(ctx, shards, TNAME("ffn_gate_inp_shexp.weight"), 1, N_EMBD, 0, 0);
    struct ggml_tensor * gate_sh  = load_tensor(ctx, shards, TNAME("ffn_gate_shexp.weight"), 2, N_EMBD, N_FF, 0);
    struct ggml_tensor * up_sh    = load_tensor(ctx, shards, TNAME("ffn_up_shexp.weight"), 2, N_EMBD, N_FF, 0);
    struct ggml_tensor * down_sh  = load_tensor(ctx, shards, TNAME("ffn_down_shexp.weight"), 2, N_FF, N_EMBD, 0);

    FILE * fo = fopen(outp, "wb");
    if (!fo) { fprintf(stderr, "cannot write %s\n", outp); return 3; }

    for (int t = 0; t < n_tok; ++t) {
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, 1);
        memcpy(x->data, xs.data() + (size_t) t * N_EMBD, N_EMBD * sizeof(float));

        // router: logits [256,1] -> softmax over all experts -> top-8 ids
        struct ggml_tensor * logits = ggml_mul_mat(ctx, router, x);
        struct ggml_tensor * probs  = ggml_soft_max(ctx, logits);
        struct ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, (int) N_USED); // [8,1] i32
        // selected probabilities: rows of probs as [1,256,1], gathered by ids -> [1,8,1]
        struct ggml_tensor * wsel = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, N_EXP, 1), ids);
        struct ggml_tensor * w8   = ggml_reshape_2d(ctx, wsel, N_USED, 1);
        struct ggml_tensor * wsum = ggml_clamp(ctx, ggml_sum_rows(ctx, w8), 6.103515625e-5f, INFINITY);
        struct ggml_tensor * wn   = ggml_div(ctx, w8, wsum); // [8,1]

        // routed experts: mul_mat_id takes b as [K, 1, 1] (broadcast over the 8 used experts)
        struct ggml_tensor * xb   = ggml_reshape_3d(ctx, x, N_EMBD, 1, 1);
        struct ggml_tensor * up   = ggml_mul_mat_id(ctx, up_e, xb, ids);      // [512, 8, 1]
        struct ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_e, xb, ids);    // [512, 8, 1]
        struct ggml_tensor * act  = ggml_mul(ctx, ggml_silu(ctx, gate), up);  // [512, 8, 1]
        struct ggml_tensor * down = ggml_mul_mat_id(ctx, down_e, act, ids);   // [2048, 8, 1]
        struct ggml_tensor * dw   = ggml_mul(ctx, down, ggml_reshape_3d(ctx, wn, 1, N_USED, 1)); // [2048, 8, 1]
        // sum over the 8 experts: transpose to [8, 2048] and sum the rows
        struct ggml_tensor * dT   = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, dw, N_EMBD, N_USED)));
        struct ggml_tensor * routed = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, dT), N_EMBD, 1); // [2048,1]

        // shared expert: silu-gated FFN, scaled by sigmoid(gate_inp_shexp . x)
        struct ggml_tensor * sg  = ggml_mul_mat(ctx, gate_sh, x);             // [512,1]
        struct ggml_tensor * su  = ggml_mul_mat(ctx, up_sh, x);               // [512,1]
        struct ggml_tensor * sh  = ggml_mul(ctx, ggml_silu(ctx, sg), su);     // [512,1]
        struct ggml_tensor * sd  = ggml_mul_mat(ctx, down_sh, sh);            // [2048,1]
        struct ggml_tensor * sgt = ggml_sigmoid(ctx, ggml_mul_mat(ctx, gate_inp_sh, x)); // [1,1]
        struct ggml_tensor * shared = ggml_mul(ctx, sd, sgt);
        struct ggml_tensor * out = ggml_add(ctx, routed, shared);

        ggml_build_forward_expand(gf, logits);
        ggml_build_forward_expand(gf, ids);
        ggml_build_forward_expand(gf, wn);
        ggml_build_forward_expand(gf, routed);
        ggml_build_forward_expand(gf, out);
        if (ggml_graph_compute_with_ctx(ctx, gf, 8) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 3; }

        fwrite(logits->data, sizeof(float), N_EXP, fo);
        fwrite(ids->data, sizeof(int32_t), N_USED, fo);
        fwrite(wn->data, sizeof(float), N_USED, fo);
        fwrite(routed->data, sizeof(float), N_EMBD, fo);
        fwrite(out->data, sizeof(float), N_EMBD, fo);
    }
    fclose(fo);
    ggml_free(ctx);
    return 0;
}
