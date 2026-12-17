/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module model;

import includes;
import utils;

struct LlamaModel {
  llama_model* model = null;              /// Model pointer
  llama_vocab* vocab = null;              /// Vocabulary pointer
  const(char)* chat = null;               /// Chat template of the model
  llama_context* ctx = null;              /// Context pointer
  mtmd_context* vision = null;            /// Vision context pointer

  llama_sampler* prose = null;            /// Free text: thinking and answers
  llama_sampler* toolGuess = null;        /// Tool call token, drawn without the grammar (fast)
  llama_sampler* toolStrict = null;       /// Tool call token, drawn with the grammar over the whole vocabulary (the fallback)
  llama_sampler* toolGrammar = null;      /// The grammar sampler inside toolStrict, to check a guess with
  llama_sampler* candidates = null;       /// GPU sampler, keeps the best tokens per position for the CPU samplers
  alias model this;
}

// Let the GPU keep the best k tokens per position for the CPU samplers, false when the backend refuses
bool candidateSampling(ref LlamaModel model, int k = 256) {
  model.candidates = llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(model.candidates, llama_sampler_init_top_k(k));
  if(llama_set_sampler(model.ctx, 0, model.candidates)) return(true);
  llama_sampler_free(model.candidates); model.candidates = null;
  return(false);
}

// Free LlamaModel resources
void free(ref LlamaModel model) {
  if (model.vision) { mtmd_free(model.vision); model.vision = null; }
  if (model.prose) { llama_sampler_free(model.prose);  model.prose = null; }
  if (model.toolGuess) { llama_sampler_free(model.toolGuess);  model.toolGuess = null; }
  if (model.toolStrict) { llama_sampler_free(model.toolStrict);  model.toolStrict = null; model.toolGrammar = null; }
  if (model.candidates) { llama_set_sampler(model.ctx, 0, null); llama_sampler_free(model.candidates); model.candidates = null; }
  if (model.ctx) { llama_free(model.ctx); model.ctx = null; }
  if (model.model) { llama_model_free(model.model); model.model = null; }
}

// Cpu or Gpu model ?
llama_model_params mCpu() { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers =  0; return(mp); }
llama_model_params mGpu() { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = -1; return(mp); }

// Model context paramters
llama_context_params context(uint32_t n_ctx = 16384, uint32_t n_batch = 512, ggml_type type = GGML_TYPE_Q8_0, bool KQVonGpu = true, uint32_t n_seq = 1) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = n_ctx * n_seq; cp.n_seq_max = n_seq; cp.n_batch = n_batch; cp.n_ubatch = n_batch;
  cp.n_threads = totalCPUs; cp.n_threads_batch = totalCPUs;
  cp.type_k = type; cp.type_v = type;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; 
  cp.op_offload = true; cp.offload_kqv = KQVonGpu; cp.no_perf = true;
  cp.n_outputs_max = 1;
  return(cp);
}

// Model embeddings parameters
llama_context_params embedding(uint32_t n_batch = 512) {
  llama_context_params cp = context(n_batch, n_batch, GGML_TYPE_Q8_0, false);
  cp.embeddings = true;
  cp.n_outputs_max = 0;
  return(cp);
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

// Fit text into maxTokens tokens, keeping the head and the tail since errors are usually at the end
string fit(LlamaModel model, string text, size_t maxTokens) {
  auto tokens = model.tokenize(text, false, true);
  if (tokens.length <= maxTokens) return(text);
  auto head = maxTokens / 3;
  return(sanitize(model.detokenize(tokens[0 .. head]) ~ "\n[... truncated ...]\n" ~ model.detokenize(tokens[$ - (maxTokens - head) .. $])));
}

// Decode a single token at position pos into the KV cache; false on failure
bool decode(ref LlamaModel model, llama_batch_ext* batch, llama_token token, llama_pos pos, llama_seq_id seq = 0) {
  llama_batch_ext_clear(batch);
  llama_batch_ext_add_token(batch, seq, token);
  llama_batch_ext_set_pos(batch, 0, &pos);
  llama_batch_ext_set_output_logits(batch, 0, true);
  return(llama_process(model.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
}

// Clean a text string by removing thinking
string clean(string txt) {
  auto x = txt.lastIndexOf("</think>\n"); return(strip(x >= 0?txt[x + "</think>\n".length .. $]: txt)); 
}

// Try to find the start token of a model
llama_token tokenOf(LlamaModel model, string token = "<|im_start|>") {
  llama_token[] im_start_tokens = model.tokenize(token, false, true);
  return((im_start_tokens.length == 1) ? im_start_tokens[0] : LLAMA_TOKEN_NULL);
}

// The marker that stands for an image in a prompt
string marker(LlamaModel model) { return(fromStringz(mtmd_get_marker(model.vision)).idup); }

// Load a model
LlamaModel load(const(char)*[] paths,
                llama_model_params mp = llama_model_default_params(),
                llama_context_params cp = llama_context_default_params(),
                llama_sampler_chain_params sp = llama_sampler_chain_default_params(),
                mtmd_context_params mcp = mtmd_context_params_default(),
                bool verbose = false) {
  if(verbose) writefln("Loading: '%s'", paths.map!fromStringz.join("', '"));
  LlamaModel model = {
    model: check(llama_model_load_from_file(paths[0], mp), "Failed to load model")
  };
  model.ctx = check(llama_init_from_model(model, cp), "Failed to create context");
  model.vocab = check(llama_model_get_vocab(model), "Failed to get vocabulary");
  model.chat = llama_model_chat_template(model, null);
  model.prose = check(llama_sampler_chain_init(sp), "Failed to initialize prose sampler");
  model.toolGuess = check(llama_sampler_chain_init(sp), "Failed to initialize tool guess sampler");
  model.toolStrict = check(llama_sampler_chain_init(sp), "Failed to initialize strict tool sampler");
  if(paths.length > 1) {
    mcp.media_marker = format("<__media_%08x__>", uniform!uint()).toStringz();
    model.vision = check(mtmd_init_from_file(paths[1], model, mcp), "Failed to load vision model");
  }
  return(model);
}

unittest {
  import utils : check;
  check(clean("<think>\nsome thoughts\n</think>\nhello"), "hello", "clean: strips think block");
  check(clean("no think block"), "no think block","clean: passthrough");
  check(clean("<think>\n</think>\n"), "", "clean: empty after think");
  check(clean("before<think>\n</think>\nafter"), "after", "clean: uses lastIndexOf");
}

