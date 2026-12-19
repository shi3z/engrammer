// TEST-ONLY reference: dequantize raw GGUF blocks with ggml's own to_float (used to validate the Rust dequantizers).
// Not part of the engine; the engine has no runtime dependency on ggml.
// usage: refdeq <ggml_type_id> <raw.bin> <n_values> <out_f32.bin>
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    enum ggml_type type = (enum ggml_type) atoi(argv[1]);
    long n = atol(argv[3]);
    FILE * f = fopen(argv[2], "rb");
    std::vector<uint8_t> raw(ggml_row_size(type, n));
    if (fread(raw.data(), 1, raw.size(), f) != raw.size()) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    const struct ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) { fprintf(stderr, "no to_float\n"); return 1; }
    std::vector<float> out(n);
    tr->to_float(raw.data(), out.data(), n);
    FILE * g = fopen(argv[4], "wb");
    fwrite(out.data(), sizeof(float), n, g);
    fclose(g);
    return 0;
}
