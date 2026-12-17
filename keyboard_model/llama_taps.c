// A thin C layer over libllama for keyboard_model/llama_backend.py: one
// sequence, fed as runs of token ids or of input embeddings (blended taps),
// with the cache trimmed back to a shared prefix between calls.  ctypes
// can't safely build llama.cpp's parameter structs, so this file does.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "llama.h"

// llama.cpp's CPU code runs on OpenMP where it was built with it, and without
// a limit its pool takes every core and spins there whatever n_threads says:
// two scoring runs at once then crawl (appleboblin/keyboard-model#38).  Weak,
// so a llama.cpp without OpenMP still loads; the limit is set only around
// each decode and put back after, so nothing else in the process feels it.
__attribute__((weak)) void omp_set_num_threads(int n);
__attribute__((weak)) int omp_get_max_threads(void);

typedef struct {
    struct llama_model * model;
    struct llama_context * ctx;
    struct llama_batch tokens;
    struct llama_batch embeds;
    int n_ctx;
    int n_embd;
    int n_vocab;
    int n_threads;
} kb_model;

static void kb_quiet(enum ggml_log_level level, const char * text, void * data) {
    (void) data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

kb_model * kb_open(const char * path, int n_ctx, int n_threads) {
    llama_log_set(kb_quiet, NULL);
    llama_backend_init();
    struct llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(path, model_params);
    if (model == NULL) {
        return NULL;
    }
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = n_ctx;
    params.n_batch = n_ctx;
    params.n_ubatch = n_ctx;
    params.n_seq_max = 1;
    params.n_threads = n_threads;
    params.n_threads_batch = n_threads;
    params.no_perf = true;
    struct llama_context * ctx = llama_init_from_model(model, params);
    if (ctx == NULL) {
        llama_model_free(model);
        return NULL;
    }
    kb_model * kb = calloc(1, sizeof(kb_model));
    kb->model = model;
    kb->ctx = ctx;
    kb->n_ctx = n_ctx;
    kb->n_threads = n_threads;
    kb->n_embd = llama_model_n_embd_inp(model);
    kb->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    kb->tokens = llama_batch_init(n_ctx, 0, 1);
    kb->embeds = llama_batch_init(n_ctx, kb->n_embd, 1);
    return kb;
}

int kb_n_embd(const kb_model * kb) { return kb->n_embd; }
int kb_n_vocab(const kb_model * kb) { return kb->n_vocab; }

// Vocabulary metadata the Python word search needs from the GGUF itself, so
// scoring a log needs no SentencePiece file next to the model.
int kb_bos_token(const kb_model * kb) {
    return llama_vocab_bos(llama_model_get_vocab(kb->model));
}
int kb_eos_token(const kb_model * kb) {
    return llama_vocab_eos(llama_model_get_vocab(kb->model));
}
int kb_pad_token(const kb_model * kb) {
    return llama_vocab_pad(llama_model_get_vocab(kb->model));
}
int kb_token_attr(const kb_model * kb, int token) {
    return (int) llama_vocab_get_attr(llama_model_get_vocab(kb->model), token);
}
const char * kb_token_text(const kb_model * kb, int token) {
    return llama_vocab_get_text(llama_model_get_vocab(kb->model), token);
}
int kb_token_to_piece(const kb_model * kb, int token, char * buffer, int capacity) {
    return llama_token_to_piece(
        llama_model_get_vocab(kb->model), token, buffer, capacity, 0, false);
}

// Which backend this llama.cpp build registers for accelerated maths:
// "blas" for a BLAS build, "cpu" for the CPU-only build the phone uses.
const char * kb_backend_name(void) {
    llama_backend_init();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            const char * name = ggml_backend_dev_name(dev);
            if (name != NULL && strstr(name, "BLAS") != NULL) {
                return "blas";
            }
        }
    }
    return "cpu";
}

// Tokenize text with llama.cpp's own tokenizer, without adding BOS/EOS.
// Returns the token count, or a negative number when the buffer is too small.
int kb_tokenize(
    const kb_model * kb,
    const char * text,
    int text_len,
    int add_special,
    int parse_special,
    int * out,
    int capacity
) {
    return llama_tokenize(
        llama_model_get_vocab(kb->model),
        text,
        text_len,
        (llama_token *) out,
        capacity,
        add_special != 0,
        parse_special != 0
    );
}

// Drop every cached position from ``pos`` on.
int kb_truncate(kb_model * kb, int pos) {
    return llama_memory_seq_rm(llama_get_memory(kb->ctx), 0, pos, -1) ? 0 : -1;
}

static void kb_fill(struct llama_batch * batch, int n, int pos0, int last_logits) {
    batch->n_tokens = n;
    for (int i = 0; i < n; i++) {
        batch->pos[i] = pos0 + i;
        batch->n_seq_id[i] = 1;
        batch->seq_id[i][0] = 0;
        batch->logits[i] = (last_logits && i == n - 1) ? 1 : 0;
    }
}

static int kb_decode(kb_model * kb, struct llama_batch batch) {
    if (omp_set_num_threads == NULL || omp_get_max_threads == NULL) {
        return llama_decode(kb->ctx, batch);
    }
    int before = omp_get_max_threads();
    omp_set_num_threads(kb->n_threads);
    int status = llama_decode(kb->ctx, batch);
    omp_set_num_threads(before);
    return status;
}

// Feed ``n`` token ids at positions pos0.. ; 0 on success.
int kb_decode_tokens(kb_model * kb, const int * ids, int n, int pos0, int last_logits) {
    if (n <= 0 || pos0 + n > kb->n_ctx) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        kb->tokens.token[i] = ids[i];
    }
    kb_fill(&kb->tokens, n, pos0, last_logits);
    return kb_decode(kb, kb->tokens);
}

// Feed ``n`` input embeddings (n * n_embd floats, row-major) at pos0.. .
int kb_decode_embeds(kb_model * kb, const float * rows, int n, int pos0, int last_logits) {
    if (n <= 0 || pos0 + n > kb->n_ctx) {
        return -1;
    }
    for (int i = 0; i < n * kb->n_embd; i++) {
        kb->embeds.embd[i] = rows[i];
    }
    kb_fill(&kb->embeds, n, pos0, last_logits);
    return kb_decode(kb, kb->embeds);
}

// The next-piece logits after the last position fed with last_logits set.
const float * kb_last_logits(kb_model * kb) {
    return llama_get_logits_ith(kb->ctx, -1);
}

void kb_close(kb_model * kb) {
    if (kb == NULL) {
        return;
    }
    llama_batch_free(kb->tokens);
    llama_batch_free(kb->embeds);
    llama_free(kb->ctx);
    llama_model_free(kb->model);
    free(kb);
}
