// Hidden-state residual memory for Qwen4 (llama.cpp). Two modes:
//  resid <model> <doc.txt> <out_prefix> <WIN> <BLOCK> <layers,comma>
//      Question-independent memory from the document alone. For every document position p and every layer L:
//      D_L[p] = h_T,L[p] - h_S,L[p], h = residual-stream mean over the hyper-connection streams after layer L
//      (tensor "l_last-L", captured with the eval callback). Teacher T sees the whole document (seq 0, incremental);
//      student S sees the WIN tokens before p (seq 1, relative positions = the WIN-token view). Writes
//      <out>.ids (int32 doc tokens) and <out>.<L>.f16 (n_doc x n_embd float16 deltas).
//  gen <model> <memory_prefix> <prompt.txt> <inject.txt> <max_new>
//      Greedy generation. Before the decode that produces answer step j, the control vector is set so that the residual
//      stream after layer L receives alpha * D_L[p] for every line "j L p alpha" in inject.txt (same layer as capture).
//      The control vector is added to every token of the decoded batch, so injection is done one token at a time.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <map>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <numeric>

static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); } std::string s; char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }

// ---- capture of the residual stream (l_last-L), averaged over the hyper-connection streams -------------
static std::map<int, std::vector<float>> g_cap;      // layer -> n_tokens * n_embd floats of the latest decode
static std::vector<int> g_cap_layers;
static int g_n_embd = 0, g_hc = 0;
static std::vector<int> g_want_layers;

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    (void) ud;
    const char * name = t->name;
    if (strncmp(name, "l_last-", 7) != 0) return false;
    int il = atoi(name + 7);
    bool want = std::find(g_want_layers.begin(), g_want_layers.end(), il) != g_want_layers.end();
    if (ask) { if (getenv("HID_DEBUG") && want) fprintf(stderr, "ask %s\n", name); return want; }
    if (!want) return true;
    if (getenv("HID_DEBUG")) fprintf(stderr, "capture %s ne %ld %ld %ld type %d buf %p\n", name, (long)t->ne[0], (long)t->ne[1], (long)t->ne[2], (int)t->type, (void*)t->buffer);
    // t: [n_embd, hc, n_tokens] f32
    const int ne0 = (int) t->ne[0], ne1 = (int) t->ne[1], ne2 = (int) t->ne[2];
    std::vector<float> raw((size_t) ne0 * ne1 * ne2);
    ggml_backend_tensor_get(t, raw.data(), 0, ggml_nbytes(t));
    std::vector<float> mean((size_t) ne0 * ne2, 0.0f);
    for (int tok = 0; tok < ne2; ++tok)
        for (int h = 0; h < ne1; ++h)
            for (int e = 0; e < ne0; ++e)
                mean[(size_t) tok * ne0 + e] += raw[(size_t) e + ne0 * (h + (size_t) ne1 * tok)] / ne1;
    g_cap[il] = std::move(mean);
    return true;
}

static llama_model* load_model(const char* path) {
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "blk\\.[0-9]+\\.ffn_.*_exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr; ov[1].buft = nullptr;
    mp.tensor_buft_overrides = ov;
    return llama_model_load_from_file(path, mp);
}

static void decode_tokens(llama_context* ctx, int32_t seq, const std::vector<llama_token>& toks, int32_t pos0, bool all_logits) {
    // decodes in chunks of 512 tokens; the capture callback keeps the last chunk
    const size_t CH = 1024;   // one decode per window+block so that the capture covers every row
    for (size_t c0 = 0; c0 < toks.size(); c0 += CH) {
        size_t n = std::min(CH, toks.size() - c0);
        llama_batch b = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            size_t k = c0 + i;
            b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t) k; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq;
            b.logits[i] = all_logits || k + 1 == toks.size();
        }
        b.n_tokens = (int32_t) n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
    }
}

static llama_context* make_ctx(llama_model* model, bool cvec_enabled) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 24576; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 2;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = nullptr;
    (void) cvec_enabled;
    return llama_init_from_model(model, cp);
}

static int run_resid(int argc, char** argv) {
    const char* mpath = argv[2]; std::string doc = slurp(argv[3]); std::string outp = argv[4];
    const int WIN = atoi(argv[5]), BLOCK = atoi(argv[6]);
    std::vector<int> layers; { std::stringstream ss(argv[7]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(atoi(t.c_str())); }
    g_want_layers = layers;
    llama_model* model = load_model(mpath);
    if (!model) return 1;
    llama_context* ctx = make_ctx(model, false);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int E = llama_model_n_embd(model);
    std::vector<llama_token> ids(doc.size() + 64);
    int n = llama_tokenize(vocab, doc.data(), (int32_t) doc.size(), ids.data(), (int32_t) ids.size(), false, true);
    ids.resize(n);
    { FILE* f = fopen((outp + ".ids").c_str(), "wb"); fwrite(ids.data(), 4, n, f); fclose(f); }
    std::map<int, std::vector<float>> T_all, S_all;   // per layer: n * E deltas
    for (int L : layers) { T_all[L].assign((size_t) n * E, 0.f); }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < n; b += BLOCK) {
        int B = std::min(BLOCK, n - b);
        std::vector<llama_token> tb(ids.begin() + b, ids.begin() + b + B);
        g_cap.clear();
        decode_tokens(ctx, 0, tb, b, true);
        std::map<int, std::vector<float>> th = g_cap;               // teacher rows for this block
        int W = std::min(WIN, b);
        llama_memory_seq_rm(mem, 1, -1, -1);
        std::vector<llama_token> sb(ids.begin() + (b - W), ids.begin() + b + B);
        g_cap.clear();
        decode_tokens(ctx, 1, sb, 0, true);
        for (int L : layers) {
            if (!th.count(L) || !g_cap.count(L) || (int) g_cap[L].size() < (W + B) * E || (int) th[L].size() < B * E) { fprintf(stderr, "no capture for layer %d (name l_last-%d not in graph)\n", L, L); exit(2); }
            const auto& tv = th[L]; const auto& sv = g_cap[L];
            for (int i = 0; i < B; ++i)
                for (int e = 0; e < E; ++e)
                    T_all[L][(size_t) (b + i) * E + e] = tv[(size_t) i * E + e] - sv[(size_t) (W + i) * E + e];
        }
        if ((b / BLOCK) % 16 == 0) fprintf(stderr, "block %d/%d %.0fs\n", b, n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int L : layers) {
        std::vector<uint16_t> h((size_t) n * E);
        for (size_t i = 0; i < h.size(); ++i) h[i] = ggml_fp32_to_fp16(T_all[L][i]);
        FILE* f = fopen((outp + "." + std::to_string(L) + ".f16").c_str(), "wb"); fwrite(h.data(), 2, h.size(), f); fclose(f);
    }
    fprintf(stderr, "resid done: %d positions, %zu layers, %.0fs\n", n, layers.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    llama_free(ctx); llama_model_free(model);
    return 0;
}

static int run_gen(int argc, char** argv) {
    const char* mpath = argv[2]; std::string mprefix = argv[3];
    std::string prompt = slurp(argv[4]); std::string inj = slurp(argv[5]); const int max_new = atoi(argv[6]);
    // memory: positions and deltas per layer
    std::vector<int32_t> doc_ids; { std::string s = slurp((mprefix + ".ids").c_str()); doc_ids.resize(s.size() / 4); memcpy(doc_ids.data(), s.data(), s.size()); }
    llama_model* model = load_model(mpath);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int E = llama_model_n_embd(model);
    const int NL = llama_model_n_layer(model);
    // injection schedule: step j, layer L, doc position p, alpha
    struct Inj { int j, L, p; float a; };
    std::vector<Inj> inj_list; { std::stringstream ss(inj); int j, L, p; float a; while (ss >> j >> L >> p >> a) inj_list.push_back({j, L, p, a}); }
    std::map<int, std::vector<float>> mem;                  // layer -> deltas (n_doc * E)
    for (auto& x : inj_list) if (!mem.count(x.L)) {
        std::string s = slurp((mprefix + "." + std::to_string(x.L) + ".f16").c_str());
        std::vector<uint16_t> h(s.size() / 2); memcpy(h.data(), s.data(), s.size());
        std::vector<float> f(h.size()); for (size_t i = 0; i < h.size(); ++i) f[i] = ggml_fp16_to_fp32(h[i]);
        mem[x.L] = f;
    }
    llama_context* ctx = make_ctx(model, true);
    std::vector<llama_token> pt(prompt.size() + 64);
    int np = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), pt.data(), (int32_t) pt.size(), false, true);
    pt.resize(np);
    llama_memory_t mem_ctx = llama_get_memory(ctx);
    llama_memory_clear(mem_ctx, true);
    decode_tokens(ctx, 0, std::vector<llama_token>(pt.begin(), pt.end() - 1), 0, false);
    llama_token last = pt.back();
    std::vector<llama_token> out;
    const llama_token eos = llama_vocab_eot(vocab) >= 0 ? llama_vocab_eot(vocab) : llama_vocab_eos(vocab);
    int pos = np - 1;
    std::vector<float> zero((size_t) E * (NL - 1), 0.0f);
    for (int j = 0; j < max_new; ++j) {
        // build the control vector for this step
        std::vector<float> cv = zero;
        for (auto& x : inj_list) if (x.j == j) {
            const std::vector<float>& d = mem[x.L];
            for (int e = 0; e < E; ++e) cv[(size_t) (x.L - 1) * E + e] += x.a * d[(size_t) x.p * E + e];
        }
        bool any = std::any_of(cv.begin(), cv.end(), [](float v){ return v != 0.0f; });
        if (any) { int32_t r = llama_set_adapter_cvec(ctx, cv.data(), cv.size(), E, 1, NL - 1); if (getenv("HID_DEBUG")) fprintf(stderr, "cvec set step %d ret %d norm %f\n", j, r, std::sqrt(std::inner_product(cv.begin(), cv.end(), cv.begin(), 0.0))); }
        else llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
        decode_tokens(ctx, 0, std::vector<llama_token>{last}, pos, true);
        const float* lg = llama_get_logits_ith(ctx, 0);
        int best = 0; for (int v = 1; v < llama_vocab_n_tokens(vocab); ++v) if (lg[v] > lg[best]) best = v;
        pos += 1;
        if (best == eos) break;
        out.push_back(best); last = best;
    }
    llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
    char buf[1 << 14];
    std::string text;
    for (auto t : out) { int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); text.append(buf, n); }
    printf("%s\n", text.c_str());
    fflush(stdout);
    llama_free(ctx); llama_model_free(model);
    return 0;
}


// ---- oracle: question-dependent residual check (technical verification, not context compression) -------------
// teacher = full document prefix + question (seq 0); its greedy answer A_T is used as teacher forcing (no gold).
// student = short prefix (seq 1). delta_j,L = h_T,L(row j) - h_S,L(row j), h = residual stream after layer L.
// Then the student generates freely with the residual added at the same answer step and layer.
static std::vector<llama_token> tokz(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    t.resize(n); return t;
}
static std::string detok(const llama_vocab* v, const std::vector<llama_token>& ts) {
    std::string out; char buf[4096];
    for (auto t : ts) { int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, true); out.append(buf, n); }
    return out;
}
static void set_cvec(llama_context* ctx, const std::map<int, std::vector<float>>& d, int E, int NL) {
    bool any = false;
    std::vector<float> cv((size_t) E * (NL - 1), 0.0f);
    for (auto& kv : d) for (int e = 0; e < E; ++e) { cv[(size_t) (kv.first - 1) * E + e] += kv.second[e]; if (kv.second[e] != 0.f) any = true; }
    if (any) llama_set_adapter_cvec(ctx, cv.data(), cv.size(), E, 1, NL - 1);
    else llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
}
static int run_oracle(int argc, char** argv) {
    // oracle model prefix_teacher.txt prefix_student.txt suffix.txt max_new layers(csv) alphas(csv)
    // Prefix KV states are saved after prefill and restored before every pass (partial seq removal is not reliable here).
    const char* mpath = argv[2];
    std::string tp = slurp(argv[3]), sp = slurp(argv[4]), sfx = slurp(argv[5]);
    const int N = atoi(argv[6]);
    std::vector<int> layers; { std::stringstream ss(argv[7]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(atoi(t.c_str())); }
    std::vector<float> alphas; { std::stringstream ss(argv[8]); std::string t; while (std::getline(ss, t, ',')) alphas.push_back(atof(t.c_str())); }
    g_want_layers = layers;
    llama_model* model = load_model(mpath);
    if (!model) return 1;
    llama_context* ctx = make_ctx(model, true);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int E = llama_model_n_embd(model), NL = llama_model_n_layer(model);
    llama_memory_t mem = llama_get_memory(ctx);
    auto T0 = tokz(vocab, tp), S0 = tokz(vocab, sp), SF = tokz(vocab, sfx);
    const llama_token eos = llama_vocab_eot(vocab) >= 0 ? llama_vocab_eot(vocab) : llama_vocab_eos(vocab);
    const int LT = (int) T0.size(), LS = (int) S0.size(), ns = (int) SF.size();
    auto t0 = std::chrono::steady_clock::now();
    // prefix states
    llama_memory_clear(mem, true);
    decode_tokens(ctx, 0, T0, 0, false);
    size_t sz0 = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> st0(sz0); llama_state_seq_get_data(ctx, st0.data(), sz0, 0);
    llama_memory_clear(mem, true);
    decode_tokens(ctx, 1, S0, 0, false);
    size_t sz1 = llama_state_seq_get_size(ctx, 1); std::vector<uint8_t> st1(sz1); llama_state_seq_get_data(ctx, st1.data(), sz1, 1);
    auto restore = [&](int which) {   // which: 0 = teacher prefix in seq 0, 1 = student prefix in seq 1
        llama_memory_clear(mem, true);
        if (which == 0) llama_state_seq_set_data(ctx, st0.data(), sz0, 0);
        else llama_state_seq_set_data(ctx, st1.data(), sz1, 1);
    };
    // 1) teacher greedy answer on the long context (no gold)
    restore(0);
    decode_tokens(ctx, 0, SF, LT, false);
    std::vector<llama_token> AT;
    int pos = LT + ns;
    for (int j = 0; j < N; ++j) {
        const float* lg = llama_get_logits_ith(ctx, -1);
        int best = 0; int nv = llama_vocab_n_tokens(vocab); for (int v = 1; v < nv; ++v) if (lg[v] > lg[best]) best = v;
        if (best == eos) break;
        AT.push_back(best);
        decode_tokens(ctx, 0, std::vector<llama_token>{best}, pos++, false);
    }
    std::string teacher_text = detok(vocab, AT);
    // 2) teacher-forced hidden states on [suffix, A_T]: teacher (seq 0) and student (seq 1)
    std::vector<llama_token> TF = SF; TF.insert(TF.end(), AT.begin(), AT.end());
    restore(0); g_cap.clear();
    decode_tokens(ctx, 0, TF, LT, true);
    std::map<int, std::vector<float>> hT = g_cap;
    restore(1); g_cap.clear();
    decode_tokens(ctx, 1, TF, LS, true);
    std::map<int, std::vector<float>> hS = g_cap;
    // 3) student free generation, with or without injected residuals (deltas[j][L])
    auto gen_student = [&](const std::map<int, std::map<int, std::vector<float>>>& deltas) {
        restore(1);
        decode_tokens(ctx, 1, SF, LS, false);
        std::vector<llama_token> out;
        llama_token last = SF.back();
        int lastpos = LS + ns - 1;
        for (int j = 0; j < N; ++j) {
            auto it = deltas.find(j);
            if (it != deltas.end()) set_cvec(ctx, it->second, E, NL); else llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
            decode_tokens(ctx, 1, std::vector<llama_token>{last}, lastpos + 1, true);
            lastpos += 1;
            const float* lg = llama_get_logits_ith(ctx, 0);
            int best = 0; int nv = llama_vocab_n_tokens(vocab); for (int v = 1; v < nv; ++v) if (lg[v] > lg[best]) best = v;
            if (best == eos) break;
            out.push_back(best); last = best;
        }
        llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
        return detok(vocab, out);
    };
    fprintf(stderr, "teacher stages %.0fs (LT=%d LS=%d)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), LT, LS);
    printf("TEACHER_LONG\t%s\n", teacher_text.c_str());
    std::map<int, std::map<int, std::vector<float>>> none;
    printf("STUDENT_ONLY\t%s\n", gen_student(none).c_str());
    fflush(stdout);
    for (int L : layers) {
        double nrm = 0;
        for (int j = 0; j < (int) AT.size(); ++j) { int r = ns - 1 + j; for (int e = 0; e < E; ++e) { double d = hT[L][(size_t) r * E + e] - hS[L][(size_t) r * E + e]; nrm += d * d; } }
        fprintf(stderr, "layer %d |delta| over answer rows %.3f\n", L, std::sqrt(nrm));
    }
    for (float a : alphas) {
        for (int L : layers) {
            std::map<int, std::map<int, std::vector<float>>> deltas;
            for (int j = 0; j < (int) AT.size(); ++j) {
                int r = ns - 1 + j;
                std::vector<float> d(E);
                for (int e = 0; e < E; ++e) d[e] = a * (hT[L][(size_t) r * E + e] - hS[L][(size_t) r * E + e]);
                deltas[j][L] = d;
            }
            printf("INJ_L%d_a%.2f\t%s\n", L, a, gen_student(deltas).c_str());
            fflush(stdout);
        }
    }
    fprintf(stderr, "oracle done %.0fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    llama_free(ctx); llama_model_free(model);
    return 0;
}

// ---- batch: many questions and conditions in one process (prefix states saved once) ------------------------
// batch model prefix_teacher.txt prefix_student.txt jobs.tsv memory_prefix max_new layers(csv)
// jobs.tsv lines: qid <TAB> cond <TAB> suffix_text (\n escaped) <TAB> spec
//   cond = teacher | student | inj ; spec = "j:L:p:alpha,..." (step j, layer L, memory position p, strength alpha)
// Memory deltas come from <memory_prefix>.<L>.f16 (question-independent, built from the document alone).
static int run_batch(int argc, char** argv) {
    const char* mpath = argv[2];
    std::string tp = slurp(argv[3]), sp = slurp(argv[4]), jobs = slurp(argv[5]);
    std::string mprefix = argv[6];
    const int N = atoi(argv[7]);
    std::vector<int> layers; { std::stringstream ss(argv[8]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(atoi(t.c_str())); }
    g_want_layers = {};   // no capture needed in batch mode
    llama_model* model = load_model(mpath);
    if (!model) return 1;
    llama_context* ctx = make_ctx(model, true);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int E = llama_model_n_embd(model), NL = llama_model_n_layer(model);
    llama_memory_t mem = llama_get_memory(ctx);
    auto T0 = tokz(vocab, tp), S0 = tokz(vocab, sp);
    const llama_token eos = llama_vocab_eot(vocab) >= 0 ? llama_vocab_eot(vocab) : llama_vocab_eos(vocab);
    const int LT = (int) T0.size(), LS = (int) S0.size();
    // memory deltas per layer
    std::map<int, std::vector<float>> mem_d;
    for (int L : layers) {
        std::string s = slurp((mprefix + "." + std::to_string(L) + ".f16").c_str());
        std::vector<uint16_t> h(s.size() / 2); memcpy(h.data(), s.data(), s.size());
        std::vector<float> f(h.size()); for (size_t i = 0; i < h.size(); ++i) f[i] = ggml_fp16_to_fp32(h[i]);
        mem_d[L] = f;
    }
    llama_memory_clear(mem, true);
    decode_tokens(ctx, 0, T0, 0, false);
    size_t sz0 = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> st0(sz0); llama_state_seq_get_data(ctx, st0.data(), sz0, 0);
    llama_memory_clear(mem, true);
    decode_tokens(ctx, 1, S0, 0, false);
    size_t sz1 = llama_state_seq_get_size(ctx, 1); std::vector<uint8_t> st1(sz1); llama_state_seq_get_data(ctx, st1.data(), sz1, 1);
    auto restore = [&](int which) {
        llama_memory_clear(mem, true);
        if (which == 0) llama_state_seq_set_data(ctx, st0.data(), sz0, 0);
        else llama_state_seq_set_data(ctx, st1.data(), sz1, 1);
    };
    std::stringstream all(jobs); std::string line;
    while (std::getline(all, line)) {
        if (line.empty()) continue;
        std::vector<std::string> f; { std::stringstream ls(line); std::string x; while (std::getline(ls, x, '\t')) f.push_back(x); }
        if (f.size() < 3) continue;
        std::string qid = f[0], cond = f[1], suf = f[2]; std::string spec = f.size() > 3 ? f[3] : "";
        for (size_t k = 0; k + 1 < suf.size(); ++k) if (suf[k] == '\\' && suf[k + 1] == 'n') { suf.replace(k, 2, "\n"); }
        auto SF = tokz(vocab, suf);
        const int ns = (int) SF.size();
        // injection: deltas[j][L] = sum of alpha * D_L[p]
        std::map<int, std::map<int, std::vector<float>>> deltas;
        if (cond.compare(0, 3, "inj") == 0 && spec != "-") {
            std::stringstream ss(spec); std::string item;
            while (std::getline(ss, item, ',')) {
                int j, L, pp; float a;
                if (sscanf(item.c_str(), "%d:%d:%d:%f", &j, &L, &pp, &a) != 4) continue;
                auto& v = deltas[j][L]; if (v.empty()) v.assign(E, 0.0f);
                for (int e = 0; e < E; ++e) v[e] += a * mem_d[L][(size_t) pp * E + e];
            }
        }
        int base = (cond == "teacher") ? 0 : 1;
        restore(base);
        const int L0 = (cond == "teacher") ? LT : LS;
        decode_tokens(ctx, base, SF, L0, false);
        std::vector<llama_token> out; int lastpos = L0 + ns - 1; llama_token last = SF.back();
        for (int j = 0; j < N; ++j) {
            auto it = deltas.find(j);
            if (it != deltas.end()) set_cvec(ctx, it->second, E, NL); else llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
            decode_tokens(ctx, base, std::vector<llama_token>{last}, lastpos + 1, true);
            lastpos += 1;
            const float* lg = llama_get_logits_ith(ctx, 0);
            int best = 0; int nv = llama_vocab_n_tokens(vocab); for (int v = 1; v < nv; ++v) if (lg[v] > lg[best]) best = v;
            if (best == eos) break;
            out.push_back(best); last = best;
        }
        llama_set_adapter_cvec(ctx, nullptr, 0, E, 0, 0);
        std::string text = detok(vocab, out);
        for (auto& c : text) if (c == '\n' || c == '\t') c = ' ';
        printf("%s\t%s\t%s\n", qid.c_str(), cond.c_str(), text.c_str());
        fflush(stdout);
    }
    llama_free(ctx); llama_model_free(model);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "resid") == 0 && argc >= 8) return run_resid(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "gen") == 0 && argc >= 7) return run_gen(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "oracle") == 0 && argc >= 9) return run_oracle(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "batch") == 0 && argc >= 9) return run_batch(argc, argv);
    fprintf(stderr, "usage:\n  %s resid model.gguf doc.txt out_prefix WIN BLOCK layers\n  %s gen model.gguf memory_prefix prompt.txt inject.txt max_new\n", argv[0], argv[0]);
    return 1;
}
