// Dump named graph tensors (per layer) during the question decode, for path C (direct eviction) and path D (evict, save,
// restore). Each tensor is written to <out>/<name>.<il>.bin with its type and shape in the file name suffix.
// usage: layerdiff model prefix.txt keep_ranges question.txt outdir pathtag(C|D)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <sstream>
#include <set>
#include <algorithm>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) exit(1); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static bool want_capture = false;
static std::string outdir;
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    if (!want_capture) return false;
    const char * name = t->name;
    static const char * keys[] = {"attn_output-", "l_last-", "indexer_score-", "indexer_sel-", "kq_mask_qsa-", "indexer_top_k-", "kqv_out-", "Kcur-", "indexer_k-", "hc_mixed-", nullptr};
    bool hit = false;
    for (int i = 0; keys[i]; ++i) if (strncmp(name, keys[i], strlen(keys[i])) == 0) hit = true;
    if (!hit) return false;
    if (ask) return true;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::string fn = outdir + "/" + std::string(name) + ".bin";
    for (auto& c : fn) if (c == ' ') c = '_';
    FILE* f = fopen(fn.c_str(), "wb");
    int32_t hdr[6] = {(int32_t) t->type, (int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3], (int32_t) buf.size()};
    fwrite(hdr, 4, 6, f); fwrite(buf.data(), 1, buf.size(), f); fclose(f);
    return true;
}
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
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string text = slurp(argv[2]);
    std::vector<llama_token> P(text.size() + 64);
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), P.data(), (int32_t) P.size(), false, true); P.resize(n);
    const int T = n;
    std::string qtext = slurp(argv[4]);
    std::vector<llama_token> Q(qtext.size() + 64);
    int nq = llama_tokenize(vocab, qtext.data(), (int32_t) qtext.size(), Q.data(), (int32_t) Q.size(), false, true); Q.resize(nq);
    llama_memory_t mem = llama_get_memory(ctx);
    std::vector<std::pair<int,int>> keep; { std::stringstream ss(argv[3]); std::string r; while (std::getline(ss, r, ',')) { int a, b; sscanf(r.c_str(), "%d-%d", &a, &b); keep.push_back({a, b}); } }
    std::sort(keep.begin(), keep.end());
    auto evict = [&]() { int cur = 0; for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); } if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T); };
    outdir = argv[5]; std::string path = argv[6];
    llama_memory_clear(mem, true); decode(ctx, P, 0);
    size_t szF = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(szF); llama_state_seq_get_data(ctx, F.data(), szF, 0);
    if (path == "T") {
        llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
        size_t need = llama_memory_hybrid_page_export(mem, 0, 40, 56, nullptr, 0);
        std::vector<uint8_t> page(need);
        size_t wrote = llama_memory_hybrid_page_export(mem, 0, 40, 56, page.data(), page.size());
        llama_memory_seq_rm(mem, 0, 40, 56);
        llama_memory_hybrid_page_import(mem, 0, page.data(), wrote, 200);
    } else if (path == "RT") {
        // round trip without relocation: export all, drop attention and indexer cells, import from cell 0
        llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
        size_t needA = llama_memory_hybrid_page_export(mem, 0, 0, T, nullptr, 0);
        std::vector<uint8_t> all(needA);
        size_t wA = llama_memory_hybrid_page_export(mem, 0, 0, T, all.data(), all.size());
        llama_memory_hybrid_attn_seq_rm(mem, 0, 0, -1);
        llama_memory_hybrid_page_import(mem, 0, all.data(), wA, 0);
    } else if (path == "R") {
        llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    }
    if (path == "D") {
        size_t szD = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> D(szD); llama_state_seq_get_data(ctx, D.data(), szD, 0);
        llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, D.data(), szD, 0);
    }
    want_capture = true;
    decode(ctx, Q, T);
    want_capture = false;
    fprintf(stderr, "captured path %s, T=%d, question tokens=%d\n", path.c_str(), T, nq);
    llama_free(ctx); llama_model_free(model); return 0;
}
