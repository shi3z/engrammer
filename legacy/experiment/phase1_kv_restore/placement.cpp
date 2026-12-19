// Does the physical placement alone change the first-question logits? Full state only (no eviction).
// L0: full state restored into a clean cache (cells start at 0).  L1: same state restored after a dummy sequence occupies
// the first 50 cells (cells start at 50).  Both restore the identical bytes; the logits are written to files.
// usage: placement model prefix.txt question.txt outL0 outL1
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static void decode(llama_context* ctx, int seq, const std::vector<llama_token>& toks, int pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) { b.token[i] = toks[i]; b.pos[i] = pos0 + (int32_t) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = i + 1 == toks.size(); }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}
static void dump_logits(llama_context* ctx, int V, const char* path) {
    FILE* f = fopen(path, "wb"); fwrite(llama_get_logits_ith(ctx, -1), 4, V, f); fclose(f);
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
    const int V = llama_vocab_n_tokens(vocab);
    std::string text = slurp(argv[2]);
    std::vector<llama_token> P(text.size() + 64);
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), P.data(), (int32_t) P.size(), false, true); P.resize(n);
    std::string qt = slurp(argv[3]);
    std::vector<llama_token> Q(qt.size() + 64);
    int nq = llama_tokenize(vocab, qt.data(), (int32_t) qt.size(), Q.data(), (int32_t) Q.size(), false, true); Q.resize(nq);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true); decode(ctx, 0, P, 0);
    size_t sz = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(sz); llama_state_seq_get_data(ctx, F.data(), sz, 0);
    // case 0: clean cache
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    decode(ctx, 0, Q, n); dump_logits(ctx, V, argv[4]);
    // case 1: a dummy sequence (seq 1, 50 tokens) takes the first cells, then the same state is restored
    llama_memory_clear(mem, true);
    std::vector<llama_token> dummy(P.begin(), P.begin() + 50);
    decode(ctx, 1, dummy, 0);
    llama_state_seq_set_data(ctx, F.data(), sz, 0);
    decode(ctx, 0, Q, n); dump_logits(ctx, V, argv[5]);
    // case 2: same full state, question decoded one token at a time (a different kernel and reduction order, same bytes)
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    for (int i = 0; i < nq; ++i) decode(ctx, 0, std::vector<llama_token>{Q[i]}, n + i);
    dump_logits(ctx, V, argv[6]);
    fprintf(stderr, "T=%d question=%d V=%d\n", n, nq, V);
    llama_free(ctx); llama_model_free(model); return 0;
}
