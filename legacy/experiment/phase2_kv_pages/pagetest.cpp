// Unit test for the KV page API (export, evict, import into different physical cells, continue).
// usage: pagetest model prefix.txt question.txt page_p0 page_p1 outdir
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) exit(1); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static void decode(llama_context* ctx, const std::vector<llama_token>& toks, int pos0, bool all) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) { b.token[i] = toks[i]; b.pos[i] = pos0 + (int32_t) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = all || i + 1 == toks.size(); }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}
static void dump_logits(llama_context* ctx, int V, const char* path) { FILE* f = fopen(path, "wb"); fwrite(llama_get_logits_ith(ctx, -1), 4, V, f); fclose(f); }
static uint64_t recr(llama_memory_t mem) { uint64_t c; size_t b; llama_memory_hybrid_recr_checksum(mem, 0, &c, &b); return c; }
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
    const int p0 = atoi(argv[4]), p1 = atoi(argv[5]); std::string out = argv[6];
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true); decode(ctx, P, 0, false);
    size_t sz = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(sz); llama_state_seq_get_data(ctx, F.data(), sz, 0);
    uint64_t cs0 = recr(mem);
    // A: contents before anything
    FILE* f = fopen((out + "_A.txt").c_str(), "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, f); fclose(f);
    // R: reference answer logits (full state, question decoded in one batch)
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    decode(ctx, Q, n, false); dump_logits(ctx, V, (out + "_LR.bin").c_str());
    // R2: same state, question token by token (numerical noise control)
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    for (int i = 0; i < nq; ++i) decode(ctx, std::vector<llama_token>{Q[i]}, n + i, false);
    dump_logits(ctx, V, (out + "_LR2.bin").c_str());
    // T: export the page, evict it, import it into free cells, continue
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), sz, 0);
    size_t need = llama_memory_hybrid_page_export(mem, 0, p0, p1, nullptr, 0);
    std::vector<uint8_t> page(need);
    size_t wrote = llama_memory_hybrid_page_export(mem, 0, p0, p1, page.data(), page.size());
    llama_memory_seq_rm(mem, 0, p0, p1);            // evict through the public API (attention + indexer)
    FILE* fb = fopen((out + "_B.txt").c_str(), "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, fb); fclose(fb);
    bool ok = llama_memory_hybrid_page_import(mem, 0, page.data(), wrote, (uint32_t) atoi(argv[7]));
    uint64_t cs_after = recr(mem);
    FILE* fc = fopen((out + "_C.txt").c_str(), "w"); llama_memory_hybrid_dump_cell_contents(mem, 0, fc); fclose(fc);
    decode(ctx, Q, n, false); dump_logits(ctx, V, (out + "_LT.bin").c_str());
    printf("export_bytes=%zu import_ok=%d recr_unchanged=%s T=%d question=%d\n", wrote, ok ? 1 : 0, cs_after == cs0 ? "YES" : "NO", n, nq);
    llama_free(ctx); llama_model_free(model); return 0;
}
