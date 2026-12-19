// Selective-KV accuracy on the LIVE eviction path (path C): for every question, restore the full prefill state,
// evict attention (and matching indexer) cells outside the keep ranges, then answer greedily (stop = <|im_end|>).
// No serialization of the sparse cache is involved.
// usage: kvlive model prefix.txt suffixes.tsv max_new "name=a-b,c-d" ["name=..."...]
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
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no %s\n", p); exit(1); } std::string s; char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static std::vector<llama_token> tokz(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    t.resize(n); return t;
}
static void decode(llama_context* ctx, const std::vector<llama_token>& toks, int pos0) {
    const size_t CH = 512;
    for (size_t c0 = 0; c0 < toks.size(); c0 += CH) {
        size_t n = std::min(CH, toks.size() - c0);
        llama_batch b = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) { size_t k = c0 + i; b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t) k; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = k + 1 == toks.size(); }
        b.n_tokens = (int32_t) n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
    }
}
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: kvpage model prefix.txt jobs.tsv max_new [kv_budget_note]\n"); return 1; }
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "blk\\.[0-9]+\\.ffn_.*_exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr; ov[1].buft = nullptr;
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 81920; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    auto eimv = tokz(vocab, "<|im_end|>");
    const llama_token eos = eimv.size() == 1 ? eimv[0] : llama_vocab_eot(vocab);
    const int max_new = atoi(argv[4]);
    auto P = tokz(vocab, slurp(argv[2]));
    const int T = (int) P.size();
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    decode(ctx, P, 0);
    size_t szF = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(szF); llama_state_seq_get_data(ctx, F.data(), szF, 0);
    printf("PREFILL\tT\t%d\tstate_bytes\t%zu\n", T, szF); fflush(stdout);
    std::stringstream jobs(slurp(argv[3])); std::string line;
    while (std::getline(jobs, line)) {
        std::vector<std::string> f; { std::stringstream ls(line); std::string x; while (std::getline(ls, x, '\t')) f.push_back(x); }
        if (f.size() < 4) continue;
        std::string method = f[0], qid = f[1], suf = f[2], ranges = f[3];
        for (size_t k = 0; k + 1 < suf.size(); ++k) if (suf[k] == '\\' && suf[k + 1] == 'n') suf.replace(k, 2, "\n");
        std::vector<std::pair<int,int>> keep;
        { std::stringstream ss(ranges); std::string r; while (std::getline(ss, r, ',')) { if (r.empty() || r == "none") continue; int a, b; sscanf(r.c_str(), "%d-%d", &a, &b); keep.push_back({a, b}); } }
        std::sort(keep.begin(), keep.end());
        int kept = 0; for (auto& r : keep) kept += r.second - r.first;
        llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
        int cur = 0;
        for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); }
        if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T);
        auto S = tokz(vocab, suf);
        decode(ctx, S, T);
        std::vector<llama_token> out; int pos = T + (int) S.size();
        for (int j = 0; j < max_new; ++j) {
            const float* lg = llama_get_logits_ith(ctx, -1);
            int best = 0; for (int v = 1; v < V; ++v) if (lg[v] > lg[best]) best = v;
            if (best == eos) break;
            out.push_back(best);
            std::vector<llama_token> one{best}; decode(ctx, one, pos++);
        }
        std::string txt; char buf[4096];
        for (auto t : out) { int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); txt.append(buf, n); }
        for (auto& c : txt) if (c == '\n' || c == '\t') c = ' ';
        printf("ANS\t%s\t%s\t%s\tkept\t%d\n", method.c_str(), qid.c_str(), txt.c_str(), kept); fflush(stdout);
    }
    llama_free(ctx); llama_model_free(model);
    return 0;
}
