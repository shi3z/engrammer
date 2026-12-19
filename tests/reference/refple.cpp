// TEST-ONLY reference for the PLE gather: ggml_get_rows on IQ4_NL rows, the same op that qwen4exp uses
// (build_inp_ple). Not part of the engine; the engine has no runtime dependency on ggml.
// The raw file holds the real 72-byte IQ4_NL rows of per_layer_token_embd.weight (copied by the Rust test),
// idx holds i32 row positions into that raw table. Output: f32 [128, n_idx] written row by row.
// usage: refple <raw.bin> <n_raw_rows> <idx.bin> <out_f32.bin>
// build (LL = llama.cpp checkout with a build/bin of libggml):
//   g++ -O2 -std=c++17 -I$LL/ggml/include refple.cpp -L$LL/build/bin -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$LL/build/bin -o refple
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<char> slurp(const char * path) {
    std::vector<char> v;
    FILE * f = fopen(path, "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(n);
    if (fread(v.data(), 1, n, f) != (size_t) n) v.clear();
    fclose(f);
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    const long n_raw = atol(argv[2]);
    std::vector<char> raw = slurp(argv[1]);
    std::vector<char> idx = slurp(argv[3]);
    if (raw.size() != (size_t) ggml_row_size(GGML_TYPE_IQ4_NL, 128) * n_raw || idx.empty()) {
        fprintf(stderr, "bad input sizes\n");
        return 1;
    }
    const long n_idx = (long) (idx.size() / sizeof(int32_t));

    struct ggml_init_params ip = { /*mem_size*/ 1024 * 1024 * 64, /*mem_buffer*/ nullptr, /*no_alloc*/ false };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * tab = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, 128, n_raw);
    memcpy(tab->data, raw.data(), ggml_nbytes(tab));
    struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_idx);
    memcpy(rows->data, idx.data(), n_idx * sizeof(int32_t));

    struct ggml_tensor * out = ggml_get_rows(ctx, tab, rows);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        return 1;
    }

    FILE * g = fopen(argv[4], "wb");
    if (!g) return 1;
    fwrite(out->data, sizeof(float), ggml_nelements(out), g);
    fclose(g);
    ggml_free(ctx);
    return 0;
}
