// print the piece text of each token id of the prefix (for page keys). Reads ids from stdin, writes one piece per line (escaped).
#include "llama.h"
#include <cstdio>
#include <string>
#include <iostream>
int main(int argc, char** argv) {
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab* v = llama_model_get_vocab(model);
    int t; char buf[512];
    while (std::cin >> t) {
        int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, true);
        std::string s(buf, n); for (auto& c : s) if (c == '\n') c = '\x01';
        printf("%s\n", s.c_str());
    }
    return 0;
}
