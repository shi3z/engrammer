// TEST-ONLY reference for the Rust operators, computed with ggml's CPU graph (ggml of llama.cpp; not an engine dependency).
// usage: refops rope <in.f32> <head_dim> <pos> <n_rot> <freq_base> <out.f32>
//        refops rms  <in.f32> <weight.f32> <n> <eps> <out.f32>
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static std::vector<float> readf(const char * p, size_t n) {
    std::vector<float> v(n); FILE * f = fopen(p, "rb"); if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "read %s\n", p); exit(3); } fclose(f); return v;
}
static void writef(const char * p, const std::vector<float> & v) { FILE * f = fopen(p, "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f); }
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    struct ggml_init_params ip = { 256u * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    struct ggml_tensor * out = nullptr;
    size_t n = 0;
    std::vector<float> res;
    if (!strcmp(argv[1], "rope")) {
        int hd = atoi(argv[3]); int pos = atoi(argv[4]); int n_rot = atoi(argv[5]); float fb = (float) atof(argv[6]);
        std::vector<float> in = readf(argv[2], hd);
        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, 1, 1);
        memcpy(x->data, in.data(), hd * 4);
        struct ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        for (int i = 0; i < 4; ++i) ((int32_t *) p->data)[i] = pos;
        int sections[4] = {11, 11, 10, 0};
        out = ggml_rope_multi(ctx, x, p, nullptr, n_rot, sections, GGML_ROPE_TYPE_IMROPE, 0, fb, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        n = hd;
    } else if (!strcmp(argv[1], "rms")) {
        int nn = atoi(argv[4]); float eps = (float) atof(argv[5]);
        std::vector<float> in = readf(argv[2], nn), w = readf(argv[3], nn);
        struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nn);
        struct ggml_tensor * wt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nn);
        memcpy(x->data, in.data(), nn * 4); memcpy(wt->data, w.data(), nn * 4);
        out = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), wt);
        n = nn;
    } else return 2;
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    res.resize(n);
    memcpy(res.data(), out->data, n * 4);
    writef(argv[argc - 1], res);
    ggml_free(ctx);
    return 0;
}
