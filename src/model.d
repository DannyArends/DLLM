/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module model;

import std.encoding : sanitize;

import includes;
import utils;

import chat : IM_START, THINK_END;

struct LlamaModel {
  llama_model* model = null;      /// Model pointer
  llama_context* ctx = null;      /// Context pointer
  llama_vocab* vocab = null;      /// Vocabulary pointer
  llama_sampler* sampler = null;  /// Sampler pointer
  llama_sampler* json = null;     /// Grammar constrained sampler chain
  llama_sampler* jsonFast = null; /// The json chain without the grammar, its token is validated against the grammar
  llama_sampler* grammar = null;  /// Grammar sampler, owned by the json chain
  mtmd_context* vision = null;    /// Vision context pointer
  alias model this;
}

// Free the sampler chains, the context and the weights stay valid
void freeSamplers(ref LlamaModel model) {
  if (model.sampler) { llama_sampler_free(model.sampler);  model.sampler = null; }
  if (model.json) { llama_sampler_free(model.json);  model.json = null; model.grammar = null; }
  if (model.jsonFast) { llama_sampler_free(model.jsonFast);  model.jsonFast = null; }
}

// Free the session resources (context and samplers), the weights stay valid for other sessions
void freeSession(ref LlamaModel model) {
  model.freeSamplers();
  if (model.ctx) { llama_free(model.ctx); model.ctx = null; }
}

// Free the session and the weights, no session made from these weights may be used afterwards
void free(ref LlamaModel model) {
  if (model.vision) { mtmd_free(model.vision); model.vision = null; }
  model.freeSession();
  if (model.model) { llama_model_free(model.model); model.model = null; }
}

// Cpu or Gpu model ?
llama_model_params mCpu() { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers =  0; return(mp); }
llama_model_params mGpu() { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = -1; return(mp); }

// Model context paramters
llama_context_params context(uint32_t n_ctx = 16384, uint32_t n_batch = 512, ggml_type type = GGML_TYPE_Q8_0, bool KQVonGpu = true, uint32_t nSeq = 1) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_batch; 
  cp.n_threads = totalCPUs; cp.n_threads_batch = totalCPUs;
  cp.type_k = type; cp.type_v = type;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; 
  cp.op_offload = true; cp.offload_kqv = KQVonGpu; cp.no_perf = true;
  cp.n_seq_max = nSeq; cp.n_outputs_max = nSeq;
  if (nSeq > 1) cp.kv_unified = false;
  return(cp);
}

// Model embeddings parameters
llama_context_params embedding(uint32_t n_batch = 512) {
  llama_context_params cp = context(n_batch, n_batch, GGML_TYPE_Q8_0, false);
  cp.embeddings = true; cp.n_outputs_max = 0;
  return(cp);
}

// Does the model think ?
bool isThinking(LlamaModel model) { return(model.tokenize("<think>", false)[0] != LLAMA_TOKEN_NULL); }

// Render chat messages to a prompt string via a chat template
string render(const(char)* chat, llama_chat_message[] msgs, bool addAssistant) {
  int n = llama_chat_apply_template(chat, msgs.ptr, msgs.length, addAssistant, null, 0);
  char[] buf = new char[n];
  llama_chat_apply_template(chat, msgs.ptr, msgs.length, addAssistant, buf.ptr, n);
  return(buf.idup);
}

// Tokenize a string prompt into tokens
llama_token[] tokenize(LlamaModel model, string txt, bool add = true, bool parse = true) {
  llama_token[] tokens;
  tokens.length = (-llama_tokenize(model.vocab, txt.ptr, cast(int)txt.length, null, 0, add, parse));
  llama_tokenize(model.vocab, txt.ptr, cast(int)txt.length, tokens.ptr, cast(int)(tokens.length), add, parse);
  return(tokens);
}

// De-tokenize a list of tokens tokens into a string
string detokenize(LlamaModel model, llama_token[] tokens) {
  auto txt = appender!string;
  char[256] buf = 0;
  for (size_t i = 0; i < tokens.length; i++) {
    int n = llama_token_to_piece(model.vocab, tokens[i], buf.ptr, buf.sizeof, 0, true);
    if (n > 0) { txt ~= cast(string)buf[0..n]; }
  }
  return(txt.data);
}

/** Fit text into maxTokens tokens, keeping the head and the tail since errors are usually at the end */
string fit(LlamaModel model, string text, size_t maxTokens) {
  auto tokens = model.tokenize(text, false, true);
  if (tokens.length <= maxTokens) return(text);
  auto head = maxTokens / 3;
  return(sanitize(model.detokenize(tokens[0 .. head]) ~ "\n[... truncated ...]\n" ~ model.detokenize(tokens[$ - (maxTokens - head) .. $])));
}

// Fill a row of a batch: a token at a position of a sequence, and if the logits of it are wanted
void setRow(ref llama_batch batch, size_t row, llama_token token, llama_pos pos, llama_seq_id seq, bool logits = true) {
  batch.token[row] = token; batch.pos[row] = pos;
  batch.n_seq_id[row] = 1; batch.seq_id[row][0] = seq;
  batch.logits[row] = logits;
}

// Clean a text string by removing thinking
string clean(string txt) {
  auto x = txt.lastIndexOf(THINK_END); return(strip(x >= 0?txt[x + THINK_END.length .. $]: txt)); 
}

// Try to find the start token of a model
llama_token tokenOf(LlamaModel model, string token = IM_START) {
  llama_token[] im_start_tokens = model.tokenize(token, false, true);
  return((im_start_tokens.length == 1) ? im_start_tokens[0] : LLAMA_TOKEN_NULL);
}

// Load the weights of a model, and its vision projector when a second path is given
LlamaModel loadWeights(const(char)*[] paths,
                       llama_model_params mp = llama_model_default_params(),
                       mtmd_context_params mcp = mtmd_context_params_default(),
                       bool verbose = false) {
  if(verbose) writefln("Loading: '%s'", paths.map!fromStringz.join("', '"));
  LlamaModel weights = {
    model: check(llama_model_load_from_file(paths[0], mp), "Failed to load model")
  };
  weights.vocab = check(llama_model_get_vocab(weights.model), "Failed to get vocabulary");
  if(paths.length > 1) {
    weights.vision = check(mtmd_init_from_file(paths[1], weights.model, mcp), "Failed to load vision model");
  }
  return(weights);
}

// Create empty sampler chains: conversation, tool calls with the grammar, and tool calls without it
void chains(ref LlamaModel model, llama_sampler_chain_params sp) {
  model.sampler = check(llama_sampler_chain_init(sp), "Failed to initialize sampler");
  model.json = check(llama_sampler_chain_init(sp), "Failed to initialize json sampler");
  model.jsonFast = check(llama_sampler_chain_init(sp), "Failed to initialize fast json sampler");
}

// Create a session on shared weights: a fresh context and empty sampler chains, the weights stay owned by the caller
LlamaModel session(LlamaModel weights,
                   llama_context_params cp = llama_context_default_params(),
                   llama_sampler_chain_params sp = llama_sampler_chain_default_params()) {
  LlamaModel result = weights;
  result.ctx = check(llama_init_from_model(result.model, cp), "Failed to create context");
  result.chains(sp);
  return(result);
}

enum int GRAMMAR_AT = 1;  /// Position of the grammar sampler in the json chain: temperature, grammar, distribution

// Fill the sampler chains of an agent session: conversation, tool calls constrained by the GBNF grammar, and the unconstrained tool call chain
void agentSamplers(ref LlamaModel model, string grammar) {
  llama_sampler_chain_add(model.sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(model.vocab), 64, 1.1f, 0.0f, 0.0f));
  llama_sampler_chain_add(model.sampler, llama_sampler_init_temp(0.7f));
  llama_sampler_chain_add(model.sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  llama_sampler_chain_add(model.json, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(model.json, llama_sampler_init_grammar(model.vocab, grammar.toStringz(), "root"));
  llama_sampler_chain_add(model.json, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  model.grammar = llama_sampler_chain_get(model.json, GRAMMAR_AT);
  llama_sampler_chain_add(model.jsonFast, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(model.jsonFast, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
}

// A copy of a model with sampler chains of its own: the context and weights are shared, the chains start fresh
LlamaModel cloned(LlamaModel model) {
  LlamaModel result = model;
  result.sampler = llama_sampler_clone(model.sampler);
  result.json = llama_sampler_clone(model.json);
  result.jsonFast = llama_sampler_clone(model.jsonFast);
  result.grammar = llama_sampler_chain_get(result.json, GRAMMAR_AT);
  foreach(chain; [result.sampler, result.json, result.jsonFast]) llama_sampler_reset(chain);
  return(result);
}

// Sample a token from the logits at idx, inside a tool call without the grammar first and only apply it to the full vocabulary when it rejects the token
llama_token sample(LlamaModel model, int idx, bool inToolCall) {
  if(model.json && inToolCall) {
    auto token = llama_sampler_sample(model.jsonFast, model.ctx, idx);
    auto single = llama_token_data(token, 1.0f, 0.0f);
    auto candidates = llama_token_data_array(&single, 1, -1, false);
    llama_sampler_apply(model.grammar, &candidates);
    if(candidates.data[0].logit == -float.infinity) return(llama_sampler_sample(model.json, model.ctx, idx));
    llama_sampler_accept(model.json, token);
    return(token);
  }
  return(llama_sampler_sample(model.sampler, model.ctx, idx));
}

// Load a model: the weights and one session
LlamaModel load(const(char)*[] paths,
                llama_model_params mp = llama_model_default_params(),
                llama_context_params cp = llama_context_default_params(),
                llama_sampler_chain_params sp = llama_sampler_chain_default_params(),
                mtmd_context_params mcp = mtmd_context_params_default(),
                bool verbose = false) {
  return(loadWeights(paths, mp, mcp, verbose).session(cp, sp));
}

unittest {
  import utils : check;
  check(clean("<think>\nsome thoughts\n</think>\nhello"), "hello", "clean: strips think block");
  check(clean("no think block"), "no think block","clean: passthrough");
  check(clean("<think>\n</think>\n"), "", "clean: empty after think");
  check(clean("before<think>\n</think>\nafter"), "after", "clean: uses lastIndexOf");
}

