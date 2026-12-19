// Logit-based evaluation (independent of free generation). For each question and each KV condition (direct eviction,
// path C): restore the full prefill state, evict, then teacher-force " ANSWER: <candidate>" + <|im_end|> and record the
// summed log-probability of every candidate, and the KL divergence of the first answer token distribution from the
// full-KV reference (the first condition listed is the reference).
// usage: kvlogit model prefix.txt suffixes.tsv "cand1;cand2;..." "name=ranges" ...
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
#include <cmath>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no %s\n", p); exit(1); } std::string s; char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static std::vector<llama_token> tokz(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    t.resize(n); return t;
}
static void decode_all(llama_context* ctx, const std::vector<llama_token>& toks, int pos0) {
    // logits for every token of the batch; the batch is split at 512 tokens, the last chunk keeps all its rows
    const size_t CH = 512;
    for (size_t c0 = 0; c0 < toks.size(); c0 += CH) {
        size_t n = std::min(CH, toks.size() - c0);
        llama_batch b = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) { size_t k = c0 + i; b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t) k; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = (int32_t) n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
    }
}
static std::vector<float> logsoftmax(const float* l, int V) {
    float m = -1e30f; for (int v = 0; v < V; ++v) m = std::max(m, l[v]);
    double s = 0; for (int v = 0; v < V; ++v) s += std::exp((double) l[v] - m);
    float lse = m + (float) std::log(s);
    std::vector<float> out(V); for (int v = 0; v < V; ++v) out[v] = l[v] - lse; return out;
}
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage\n"); return 1; }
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
    auto P = tokz(vocab, slurp(argv[2]));
    const int T = (int) P.size();
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    decode_all(ctx, P, 0);
    size_t szF = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(szF); llama_state_seq_get_data(ctx, F.data(), szF, 0);
    std::vector<std::string> cands; { std::stringstream ss(argv[4]); std::string c; while (std::getline(ss, c, ';')) if (!c.empty()) cands.push_back(c); }
    std::vector<std::pair<std::string, std::string>> sfx;
    { std::stringstream ss(slurp(argv[3])); std::string line;
      while (std::getline(ss, line)) { size_t t = line.find('\t'); if (t == std::string::npos) continue;
        std::string s = line.substr(t + 1); for (size_t k = 0; k + 1 < s.size(); ++k) if (s[k] == '\\' && s[k + 1] == 'n') s.replace(k, 2, "\n");
        sfx.push_back({line.substr(0, t), s}); } }
    auto eim = tokz(vocab, "<|im_end|>");
    std::vector<std::vector<float>> ref_first(sfx.size());
    for (int ci = 5; ci < argc; ++ci) {
        std::string spec = argv[ci]; size_t eq = spec.find('=');
        std::string name = spec.substr(0, eq), ranges = spec.substr(eq + 1);
        std::vector<std::pair<int,int>> keep;
        { std::stringstream ss(ranges); std::string r; while (std::getline(ss, r, ',')) { if (r.empty() || r == "none") continue; int a, b; sscanf(r.c_str(), "%d-%d", &a, &b); keep.push_back({a, b}); } }
        std::sort(keep.begin(), keep.end());
        int kept = 0; for (auto& r : keep) kept += r.second - r.first;
        for (size_t q = 0; q < sfx.size(); ++q) {
            auto S = tokz(vocab, sfx[q].second);
            std::vector<float> first_lp;
            for (auto& cand : cands) {
                llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
                int cur = 0;
                for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); }
                if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T);
                auto C = tokz(vocab, " ANSWER: " + cand);
                C.insert(C.end(), eim.begin(), eim.end());
                std::vector<llama_token> all = S; all.insert(all.end(), C.begin(), C.end());
                decode_all(ctx, all, T);
                // log-probability of candidate tokens: row (|S|-1+j) predicts C[j]
                double lp = 0;
                for (size_t j = 0; j < C.size(); ++j) {
                    auto l = logsoftmax(llama_get_logits_ith(ctx, (int) (S.size() - 1 + j)), V);
                    lp += l[C[j]];
                }
                if (cand == cands[0]) first_lp = logsoftmax(llama_get_logits_ith(ctx, (int) (S.size() - 1)), V);
                printf("LOGIT\t%s\t%s\t%s\t%.4f\t%zu\tkept\t%d\n", name.c_str(), sfx[q].first.c_str(), cand.c_str(), lp, C.size(), kept);
            }
            // KL of the first-token distribution from the full-KV reference (first condition)
            {
                llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
                int cur = 0;
                for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); }
                if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T);
                decode_all(ctx, S, T);
                auto lp = logsoftmax(llama_get_logits_ith(ctx, (int) (S.size() - 1)), V);
                if (ref_first[q].empty()) ref_first[q] = lp;
                double kl = 0; for (int v = 0; v < V; ++v) { double p = std::exp(ref_first[q][v]); kl += p * (ref_first[q][v] - lp[v]); }
                printf("KL\t%s\t%s\t%.6f\n", name.c_str(), sfx[q].first.c_str(), kl);
            }
            fflush(stdout);
        }
    }
    llama_free(ctx); llama_model_free(model);
    return 0;
}
