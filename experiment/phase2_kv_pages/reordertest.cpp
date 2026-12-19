// Reference (gather) implementation test: relocate a page, then rewrite ALL attention and indexer cells in logical order
// (export every position, drop the attention/indexer cells, import in ascending position from cell 0). Recurrent state is
// not touched. Then the question is decoded and compared with the full-KV reference.
// usage: reordertest model prefix.txt question.txt outprefix
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static void decode(llama_context* ctx, const std::vector<llama_token>& toks, int pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) { b.token[i] = toks[i]; b.pos[i] = pos0 + (int32_t) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == toks.size(); }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}
static void dump_logits(llama_context* ctx, int V, const char* path) { FILE* f = fopen(path, "wb"); fwrite(llama_get_logits_ith(ctx, -1), 4, V, f); fclose(f); }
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
    std::string out = argv[4];
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true); decode(ctx, P, 0);
    size_t sz = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(sz); llama_state_seq_get_data(ctx, F.data(), sz, 0);
    { uint64_t c_; size_t b_; llama_memory_hybrid_recr_checksum(mem, 0, &c_, &b_); fprintf(stderr, "recr %s %016llx %zu\n", "after prefill", (unsigned long long) c_, b_); }
    // R: reference
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    decode(ctx, Q, n); dump_logits(ctx, V, (out + "_R.bin").c_str());
    { uint64_t c_; size_t b_; llama_memory_hybrid_recr_checksum(mem, 0, &c_, &b_); fprintf(stderr, "recr %s %016llx %zu\n", "after restore", (unsigned long long) c_, b_); }
    if (getenv("RO_SKIP")==nullptr) {
    // relocate page 40-56 to cells from 200 (as in the page unit test)
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    size_t need = llama_memory_hybrid_page_export(mem, 0, 40, 56, nullptr, 0);
    std::vector<uint8_t> page(need);
    size_t wrote = llama_memory_hybrid_page_export(mem, 0, 40, 56, page.data(), page.size());
    llama_memory_seq_rm(mem, 0, 40, 56);
    llama_memory_hybrid_page_import(mem, 0, page.data(), wrote, 200);
    { uint64_t c_; size_t b_; llama_memory_hybrid_recr_checksum(mem, 0, &c_, &b_); fprintf(stderr, "recr %s %016llx %zu\n", "after relocation", (unsigned long long) c_, b_); }
    }
    if (getenv("RO_SKIP")) { llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0); }
    // logical reorder: export everything (ascending position), drop attention/indexer cells, import from cell 0
    size_t needA = llama_memory_hybrid_page_export(mem, 0, 0, n, nullptr, 0);
    std::vector<uint8_t> all(needA);
    size_t wA = llama_memory_hybrid_page_export(mem, 0, 0, n, all.data(), all.size());
    llama_memory_hybrid_attn_seq_rm(mem, 0, 0, -1);   // attention and indexer only: the recurrent state must survive
    bool ok = llama_memory_hybrid_page_import(mem, 0, all.data(), wA, 0);
    fprintf(stderr, "reordered all %d positions, import ok %d\n", n, ok ? 1 : 0);
    { FILE* fd = fopen((out + "_dump.txt").c_str(), "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, fd); fclose(fd); }
    { FILE* fr2 = fopen((out + "_recr.txt").c_str(), "w"); uint64_t c; size_t b; llama_memory_hybrid_recr_checksum(mem, 0, &c, &b); fprintf(fr2, "%016llx %zu\n", (unsigned long long) c, b); fclose(fr2); }
    decode(ctx, Q, n); dump_logits(ctx, V, (out + "_LO.bin").c_str());
    llama_free(ctx); llama_model_free(model); return 0;
}
