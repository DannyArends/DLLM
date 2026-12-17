/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module agent;

import includes;
import utils;

import model : clean, decode, detokenize, LlamaModel, marker, tokenOf, tokenize;
import rag : RAG;
import summary : summarize;
import timing : Timing;

enum size_t GEN_RESERVE = 2048;   /// Tokens kept free for the next response when the size of a tool result is decided
enum string timingFmt = "\n===[%.1f tok/s, sample %.1f ms/tok, decode %.1f ms/tok]\n";

struct Agent {
  LlamaModel model;               /// LlamaModel used for the Agent
  llama_chat_message[] history;   /// Message history
  mtmd_bitmap*[] bitmaps;         /// Bitmaps loaded for the current process()
  string[] tmp;                   /// List of tmp files to be cleaned on exit
  llama_seq_id seq = 0;           /// Sequence of the agent in the shared context
  llama_pos kvPos = 0;            /// Current Key-Value cache position (in tokens)
  size_t kvMsgs = 0;              /// Number of history messages the KV cache currently represents, 0 is none
  RAG rag;                        /// Retrieval-Augmented Generation model
  LlamaModel summarizer;          /// Model that condenses the history
  Timing time;                    /// Where the time went
  bool running = true;            /// Is the agent running (false = OneShot)
  bool verbose = false;           /// verbose output
  alias model this;
}

// Render chat messages to a prompt string via the model's chat template
string render(const(char)* chat, llama_chat_message[] msgs, bool addAssistant) {
  int n = llama_chat_apply_template(chat, msgs.ptr, msgs.length, addAssistant, null, 0);
  char[] buf = new char[n];
  llama_chat_apply_template(chat, msgs.ptr, msgs.length, addAssistant, buf.ptr, n);
  return(buf.idup);
}

enum string budgetFmt = "<think>\nBudget: %d tokens\n";

// Generate the prompt addition for the history messages from onwards, the ones before it are already in the KV cache
string prompt(ref Agent agent, bool addAssistant = true, size_t from = 0) {
  string prompt = render(agent.chat, agent.history[from .. $], addAssistant);
  if(agent.verbose) writefln("===\n%s===", prompt);
  if(addAssistant) {
    size_t used = agent.kvPos + agent.tokenize(prompt, false, true).length;
    size_t ctxLimit = llama_n_ctx_seq(agent.ctx);
    prompt ~= format(budgetFmt, ctxLimit > used ? ctxLimit - used : 0);
  }
  return(prompt);
}

// Condense history when KV pressure exceeds threshold. Returns true if condensed.
bool condense(ref Agent agent, float threshold = 0.60f, size_t keepTurns = 4) {
  if (agent.kvPos < cast(size_t)(llama_n_ctx_seq(agent.ctx) * threshold)) return false;

  writeln("[condense] KV pressure, summarizing history...");
  auto sysMsg = agent.history[0];
  auto tail = agent.history.length > keepTurns ? agent.history[$ - keepTurns .. $] : [];
  auto head = agent.history.length > keepTurns ? agent.history[1 .. $ - keepTurns] : agent.history[1 .. $];
  auto summary = agent.summarizer.summarize(head);
  agent.history = [sysMsg, llama_chat_message(toStringz("assistant"), toStringz(summary))] ~ tail;
  agent.kvMsgs = 0;
  writefln("[condense] Done. ~%d chars.", summary.length);
  return true;
}

// Process text (with optional images) and eval into KV cache, updating kvPos
bool process(ref Agent agent, string text, bool add = true, bool parse = true) {
  if(agent.vision is null) return(agent.evaluate(agent.tokenize(text, add, parse)));
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  scope(exit) mtmd_input_chunks_free(chunks);

  if(agent.verbose) writefln("[DEBUG] %d bmps, text contains %d markers", agent.bitmaps.length, text.count(agent.marker));

  // Tokenize text & Images
  mtmd_input_text input = { text: text.toStringz(), text_len: text.length, add_special: add, parse_special: parse };
  auto t0 = MonoTime.currTime;
  auto t = mtmd_tokenize(agent.vision, chunks, &input, agent.bitmaps.ptr, agent.bitmaps.length);

  // Evaluate into KV cache, only when tokenization succeeded
  auto r = (t != 0) ? t : mtmd_helper_eval_chunks(agent.vision, agent.ctx, chunks, agent.kvPos, agent.seq, llama_n_batch(agent.ctx), true, &agent.kvPos);

  agent.time.usPrefill += (MonoTime.currTime - t0).total!"usecs";
  agent.time.nPrefill += chunks.nTokens;

  foreach(ref msg; agent.history) { msg.content = toStringz(fromStringz(msg.content).replace(agent.marker, "[media]")); }
  foreach(bmp; agent.bitmaps) mtmd_bitmap_free(bmp);
  agent.bitmaps = [];
  return(r == 0);
}

// Eval tokens into the KV cache in batches, only the last one gets logits
bool evaluate(ref Agent agent, llama_token[] tokens) {
  auto batch = llama_batch_ext_init(agent.ctx);
  scope(exit) llama_batch_ext_free(batch);
  size_t done = 0;
  foreach(chunk; tokens.chunks(llama_n_batch(agent.ctx))) {
    llama_batch_ext_clear(batch);
    foreach(i, token; chunk) {
      llama_pos at = agent.kvPos + cast(llama_pos)(done + i);
      llama_batch_ext_add_token(batch, agent.seq, token);
      llama_batch_ext_set_pos(batch, cast(int)i, &at);
      llama_batch_ext_set_output_logits(batch, cast(int)i, done + i == tokens.length - 1);
    }
    if(llama_process(agent.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return(false);
    done += chunk.length;
  }
  agent.kvPos += cast(llama_pos)tokens.length;
  return(true);
}

// Add non-thinking part of the response to history
string clean(ref Agent agent, llama_token[] tokens) {
  auto noThink = agent.detokenize(tokens).clean();
  agent.history ~= llama_chat_message(toStringz("assistant"), toStringz(noThink));
  agent.kvMsgs = agent.process("<|im_end|>\n", false) ? agent.history.length : 0;  // Close the assistant message in the KV cache, 0 forces a full prefill
  return(noThink);
}

// Clear the KV-cache
void clear(ref Agent agent) { llama_memory_seq_rm(llama_get_memory(agent.ctx), agent.seq, -1, -1); agent.kvPos = 0; agent.kvMsgs = 0; }

// Generate a reponse
llama_token[] generate(ref Agent agent, bool verbose = true, bool time = true, size_t maxTokens = size_t.max) {
  auto batch = llama_batch_ext_init(agent.ctx);
  scope(exit) llama_batch_ext_free(batch);

  llama_token im_start = agent.tokenOf("<|im_start|>");
  llama_token[] response;
  string tBuf;
  enum size_t MAX_TAG = "</tool_call>".length;
  bool inToolCall = false;
  size_t i = 0;
  auto t0 = MonoTime.currTime;
  long usSample = 0, usDecode = 0;

  for(i = 0; i < min(maxTokens, llama_n_ctx_seq(agent.ctx) - agent.kvPos); i++) {
    // Figure out the sampler, and sample a token
    llama_token token;
    auto ts = MonoTime.currTime;
    if(inToolCall) {
      token = llama_sampler_sample(agent.toolGuess, agent.ctx, -1);
      auto single = llama_token_data(token, 1.0f, 0.0f);
      auto candidates = llama_token_data_array(&single, 1, -1, false);
      llama_sampler_apply(agent.toolGrammar, &candidates);
      if(candidates.data[0].logit == -float.infinity) {
        token = llama_sampler_sample(agent.toolStrict, agent.ctx, -1);
      }else{ llama_sampler_accept(agent.toolStrict, token); }
    } else { token = llama_sampler_sample(agent.prose, agent.ctx, -1); }
    usSample += (MonoTime.currTime - ts).total!"usecs";

    // Break on EOG, continue on null & start tokens
    if(llama_vocab_is_eog(agent.vocab, token)){ break; }
    if(im_start != LLAMA_TOKEN_NULL && token == im_start){ break; }

    // Add the token, detokenize, and print
    response ~= token;
    string strTok = agent.detokenize([token]);
    if(verbose) { write(strTok); if(i % 20 == 0){ stdout.fflush(); } }

    // Add string representation of token, and check for tool call
    tBuf ~= strTok;
    if(tBuf.length > MAX_TAG) tBuf = tBuf[$ - MAX_TAG .. $];
    if(!inToolCall && tBuf.endsWith("<tool_call>")) { inToolCall = true;  tBuf = ""; }
    if(inToolCall && tBuf.endsWith("</tool_call>")) { inToolCall = false; tBuf = ""; llama_sampler_reset(agent.toolStrict); }
    auto td = MonoTime.currTime;
    bool ok = agent.decode(batch, token, agent.kvPos + cast(int)response.length - 1, agent.seq);
    llama_synchronize(agent.ctx);  // The GPU is asynchronous, count its wait as decode
    usDecode += (MonoTime.currTime - td).total!"usecs";
    if(!ok) break;
  }
  if (time) {
    size_t n = response.length > 0 ? response.length : 1;
    writef(timingFmt, i * 1000.0 / (MonoTime.currTime - t0).total!"msecs", usSample / 1000.0 / n, usDecode / 1000.0 / n);
  }
  agent.time.usSample += usSample; agent.time.usDecode += usDecode; agent.time.nGenerate += response.length;
  agent.kvPos += response.length;
  return(response);
}

