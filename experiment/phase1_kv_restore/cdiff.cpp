// Compare the physical cell contents after direct eviction (path C) and after eviction + save + restore (path D).
// usage: cdiff model prefix.txt keep_ranges outC outD
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) exit(1); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static void decode(llama_context* ctx, const std::vector<llama_token>& toks, int pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) { b.token[i] = toks[i]; b.pos[i] = pos0 + (int32_t) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == toks.size(); }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}
int main(int argc, char** argv) {
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "blk\\.[0-9]+\\.ffn_.*_exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr; ov[1].buft = nullptr; mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = 81920; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string text = slurp(argv[2]);
    std::vector<llama_token> P(text.size() + 64);
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), P.data(), (int32_t) P.size(), false, true); P.resize(n);
    const int T = n;
    llama_memory_t mem = llama_get_memory(ctx);
    std::vector<std::pair<int,int>> keep; { std::stringstream ss(argv[3]); std::string r; while (std::getline(ss, r, ',')) { int a, b; sscanf(r.c_str(), "%d-%d", &a, &b); keep.push_back({a, b}); } }
    std::sort(keep.begin(), keep.end());
    auto evict = [&]() { int cur = 0; for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); } if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T); };
    llama_memory_clear(mem, true); decode(ctx, P, 0);
    size_t szF = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(szF); llama_state_seq_get_data(ctx, F.data(), szF, 0);
    // path C
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0); evict();
    FILE* fc = fopen(argv[4], "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, fc); fclose(fc);
    // path D
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0); evict();
    size_t szD = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> D(szD); llama_state_seq_get_data(ctx, D.data(), szD, 0);
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, D.data(), szD, 0);
    FILE* fd = fopen(argv[5], "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, fd); fclose(fd);
    printf("T=%d kept_ranges=%zu\n", T, keep.size());
    llama_free(ctx); llama_model_free(model); return 0;
}
