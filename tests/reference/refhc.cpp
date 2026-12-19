// TEST-ONLY reference: hyper-connection mix / combine computed with ggml's CPU graph API.
// Mirrors llama.cpp src/models/qwen4exp.cpp build_hc_mix and build_hc_combine (non-fused paths).
// Not part of the engine; the engine has no runtime dependency on ggml.
//
// usage:
//   refhc mix <attn|ffn|head> <layer> <n_embd> <hc> <T> <x.f32> <out.f32> <gguf part>...
//       x.f32: T tokens of [hc, n_embd] f32 (stream-major). Output: mixed [T, n_embd] then, for attn/ffn,
//       inject [T, hc]. Weights are read from the GGUF parts (raw bytes, ggml types kept as stored).
//   Env REFHC_F32=1 dequantizes weights with ggml to_float and uses F32 matmuls (no activation quantization).
//   refhc combine <n_embd> <hc> <T> <res.f32> <block.f32> <inject.f32> <out.f32>
//       res: [T, hc, n_embd], block: [T, n_embd], inject: [T, hc]; out: [T, hc, n_embd].
//
// build: g++ -O2 -std=c++17 -I <llama.cpp>/ggml/include -o refhc tests/reference/refhc.cpp
//        -L <llama.cpp>/build/bin -lggml -lggml-base -lggml-cpu -Wl,-rpath,<llama.cpp>/build/bin
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Part {
    gguf_context * g;
    ggml_context * meta;
    std::string    path;
    size_t         data_off;
};

[[noreturn]] static void die(const char * msg, const char * what = "") {
    fprintf(stderr, "refhc: %s %s\n", msg, what);
    exit(1);
}

static std::vector<Part> open_parts(int n, char ** paths) {
    std::vector<Part> ps;
    for (int i = 0; i < n; ++i) {
        Part p;
        p.meta = nullptr;
        gguf_init_params params;
        params.no_alloc = true;   // only tensor infos and offsets; data is read on demand
        params.ctx = &p.meta;
        p.g = gguf_init_from_file(paths[i], params);
        if (!p.g) die("cannot open", paths[i]);
        p.path = paths[i];
        p.data_off = gguf_get_data_offset(p.g);
        ps.push_back(p);
    }
    return ps;
}

static std::vector<float> read_f32(const char * path, size_t n) {
    std::vector<float> v(n);
    FILE * f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    size_t got = fread(v.data(), sizeof(float), n, f);
    fclose(f);
    if (got != n) die("short f32 file", path);
    return v;
}

static void write_f32(const char * path, const void * data, size_t bytes) {
    FILE * f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fwrite(data, 1, bytes, f);
    fclose(f);
}

// Create a tensor of the GGUF type with shape [ne0, ne1] (the stored shape may differ, e.g. a [n_embd*hc]
// vector used as [n_embd, hc]) and copy the stored bytes into it.
static ggml_tensor * load(ggml_context * ctx, const std::vector<Part> & ps, const std::string & name,
                          int64_t ne0, int64_t ne1) {
    for (const Part & p : ps) {
        int64_t id = gguf_find_tensor(p.g, name.c_str());
        if (id < 0) continue;
        ggml_tensor * m = ggml_get_tensor(p.meta, name.c_str());
        // REFHC_F32=1: dequantize with ggml's to_float and use F32 matmuls, which removes the
        // activation quantization that ggml applies inside quantized mul_mat (isolates the Rust side).
        const char * env_f32 = getenv("REFHC_F32");
        const bool to_f32 = env_f32 && env_f32[0] == '1' && m->type != GGML_TYPE_F32;
        ggml_tensor * t = ggml_new_tensor_2d(ctx, to_f32 ? GGML_TYPE_F32 : m->type, ne0, ne1);
        size_t nb = ggml_nbytes(m);
        if (nb != ggml_nbytes(t) && !to_f32) die("shape mismatch for", name.c_str());
        if (to_f32 && ggml_nelements(m) != ggml_nelements(t)) die("shape mismatch for", name.c_str());
        FILE * f = fopen(p.path.c_str(), "rb");
        if (!f) die("cannot reopen", p.path.c_str());
        fseek(f, (long) (p.data_off + gguf_get_tensor_offset(p.g, id)), SEEK_SET);
        std::vector<uint8_t> raw(nb);
        if (fread(raw.data(), 1, nb, f) != nb) die("short read for", name.c_str());
        fclose(f);
        if (to_f32) {
            ggml_get_type_traits(m->type)->to_float(raw.data(), (float *) t->data, ggml_nelements(m));
        } else {
            memcpy(t->data, raw.data(), nb);
        }
        return t;
    }
    die("tensor not found", name.c_str());
}

static const ggml_tensor * meta_shape(const std::vector<Part> & ps, const std::string & name) {
    for (const Part & p : ps) {
        if (gguf_find_tensor(p.g, name.c_str()) >= 0) return ggml_get_tensor(p.meta, name.c_str());
    }
    die("tensor not found", name.c_str());
}

static float rms_eps(const std::vector<Part> & ps) {
    for (const Part & p : ps) {
        int64_t id = gguf_find_key(p.g, "qwen4exp.attention.layer_norm_rms_epsilon");
        if (id >= 0) return gguf_get_val_f32(p.g, id);
    }
    die("missing rms epsilon metadata", "");
}

static int cmd_mix(int argc, char ** argv) {
    if (argc < 10) die("usage: refhc mix <attn|ffn|head> <layer> <n_embd> <hc> <T> <x.f32> <out.f32> <gguf>...", "");
    std::string sub = argv[2];
    int layer = atoi(argv[3]);
    const int64_t nE = atoll(argv[4]);
    const int64_t H  = atoll(argv[5]);
    const int64_t T  = atoll(argv[6]);
    const char * in_path = argv[7];
    const char * out_path = argv[8];
    std::vector<Part> ps = open_parts(argc - 9, argv + 9);

    const bool has_inject = sub != "head";
    // tensor name prefix: blk.N.hc_attn / blk.N.hc_ffn, or output_hc for the output head
    const std::string prefix = has_inject ? "blk." + std::to_string(layer) + ".hc_" + sub : std::string("output_hc");
    const int64_t hc_dim = nE * H;

    // up is stored as [low_rank, hc_dim]
    const int64_t lr = meta_shape(ps, prefix + "_up.weight")->ne[0];
    if (meta_shape(ps, prefix + "_up.weight")->ne[1] != hc_dim) die("up shape does not match n_embd*hc", "");
    const float eps = rms_eps(ps);

    ggml_init_params ip;
    ip.mem_size   = 512u * 1024u * 1024u;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("ggml_init failed", "");

    ggml_tensor * gamma = load(ctx, ps, prefix + "_norm.weight", nE, H);
    ggml_tensor * W_up  = load(ctx, ps, prefix + "_up.weight", lr, hc_dim);
    ggml_tensor * W_di  = has_inject ? load(ctx, ps, prefix + "_down_inject.weight", hc_dim, lr + H) : nullptr;
    ggml_tensor * W_dn  = has_inject ? nullptr : load(ctx, ps, prefix + "_down.weight", hc_dim, lr);

    // input [n_embd, hc, T]
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nE, H, T);
    std::vector<float> xin = read_f32(in_path, (size_t) (nE * H * T));
    memcpy(x->data, xin.data(), xin.size() * sizeof(float));

    // grouped RMSNorm with the [n_embd, hc] gamma, then [hc_dim, T]
    ggml_tensor * xn = ggml_rms_norm(ctx, x, eps);
    xn = ggml_mul(ctx, xn, gamma);
    xn = ggml_reshape_2d(ctx, xn, hc_dim, T);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (has_inject) {
        ggml_tensor * li = ggml_mul_mat(ctx, W_di, xn);      // [lr + hc, T], rows 0..lr: down, lr..: inject
        li = ggml_scale(ctx, li, 1.0f / (float) H);
        lo     = ggml_view_2d(ctx, li, lr, T, li->nb[1], 0);
        inject = ggml_cont(ctx, ggml_view_2d(ctx, li, H, T, li->nb[1], lr * sizeof(float)));
    } else {
        lo = ggml_scale(ctx, ggml_mul_mat(ctx, W_dn, xn), 1.0f / (float) H);
    }
    lo = ggml_silu(ctx, lo);
    ggml_tensor * gate = ggml_mul_mat(ctx, W_up, lo);         // [hc_dim, T]

    // sigmoid gate, then the mean over the streams
    ggml_tensor * gated = ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate));
    gated = ggml_reshape_3d(ctx, gated, nE, H, T);
    ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, nE, T, gated->nb[2], 0));
    for (int64_t c = 1; c < H; ++c) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, nE, T, gated->nb[2], c * gated->nb[1]));
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) H);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mixed);
    if (inject) ggml_build_forward_expand(gf, inject);
    if (ggml_graph_compute_with_ctx(ctx, gf, 4) != GGML_STATUS_SUCCESS) die("compute failed", "");

    write_f32(out_path, mixed->data, ggml_nbytes(mixed));
    if (inject) {
        FILE * f = fopen(out_path, "ab");
        if (!f) die("cannot append", out_path);
        fwrite(inject->data, 1, ggml_nbytes(inject), f);
        fclose(f);
    }
    ggml_free(ctx);
    return 0;
}

static int cmd_combine(int argc, char ** argv) {
    if (argc < 9) die("usage: refhc combine <n_embd> <hc> <T> <res.f32> <block.f32> <inject.f32> <out.f32>", "");
    const int64_t nE = atoll(argv[2]);
    const int64_t H  = atoll(argv[3]);
    const int64_t T  = atoll(argv[4]);

    ggml_init_params ip;
    ip.mem_size   = 64u * 1024u * 1024u;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("ggml_init failed", "");

    ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nE, H, T);
    ggml_tensor * blk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nE, T);
    ggml_tensor * inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    memcpy(res->data, read_f32(argv[5], (size_t) (nE * H * T)).data(), ggml_nbytes(res));
    memcpy(blk->data, read_f32(argv[6], (size_t) (nE * T)).data(), ggml_nbytes(blk));
    memcpy(inj->data, read_f32(argv[7], (size_t) (H * T)).data(), ggml_nbytes(inj));

    // w = 2 * sigmoid(inject) [1, hc, T]; cur = residual + block * w
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f), 1, H, T);
    ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, blk, nE, 1, T), nE, H, T, 1);
    ggml_tensor * cur = ggml_add(ctx, res, ggml_mul(ctx, b, w));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cur);
    if (ggml_graph_compute_with_ctx(ctx, gf, 4) != GGML_STATUS_SUCCESS) die("compute failed", "");
    write_f32(argv[8], cur->data, ggml_nbytes(cur));
    ggml_free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: refhc mix|combine ...", "");
    if (!strcmp(argv[1], "mix")) return cmd_mix(argc, argv);
    if (!strcmp(argv[1], "combine")) return cmd_combine(argc, argv);
    die("unknown command", argv[1]);
}
