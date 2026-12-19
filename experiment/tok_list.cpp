// Tokenize each line of a text file with the GGUF vocabulary (vocab only, fast). Output: one JSON-like list per line.
#include "llama.h"
#include <cstdio>
#include <string>
#include <vector>
#include <iostream>
int main(int argc, char** argv) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<llama_token> t(line.size() + 64);
        int n = llama_tokenize(vocab, line.data(), (int)line.size(), t.data(), (int)t.size(), false, true);
        if (n < 0) { t.resize(-n); n = llama_tokenize(vocab, line.data(), (int)line.size(), t.data(), (int)t.size(), false, true); }
        for (int i = 0; i < n; ++i) printf("%d%c", t[i], i + 1 < n ? ' ' : '\n');
    }
    return 0;
}
