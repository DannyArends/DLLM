/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module agent;

import includes;
import utils;

import model : clean, detokenize, LlamaModel, tokenize;
import rag : RAG;
import summary : Summary, summarize;
import swarm : Job, Swarm;

enum size_t GEN_BUDGET = 2048;  /// Tokens reserved for the model's next response, also told to the model

struct Agent {
  LlamaModel model;               /// LlamaModel used for the Agent
  const(char)* chat;              /// Chat template
  llama_chat_message[] history;   /// Message history
  mtmd_bitmap*[] bitmaps;         /// Bitmaps loaded for the current process()
  string[] tmp;                   /// List of tmp files to be cleaned on exit
  llama_pos kvPos = 0;            /// Current Key-Value cache position (in tokens)
  size_t kvMsgs = 0;              /// Number of history messages the KV cache currently represents
  llama_seq_id seq = 0;           /// Sequence id of the agent in the shared context
  size_t id = 0;                  /// Agent number, 0 is the master that talks to the user
  RAG rag;                        /// Retrieval-Augmented Generation model
  Summary summary;                /// Summary model
  Swarm swarm;                    /// Scheduler thread that owns the llama context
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

// Generate a full prompt addition
string prompt(ref Agent agent, bool addAssistant = true, size_t from = 0) {
  string prompt = render(agent.chat, agent.history[from .. $], addAssistant);
  if(agent.verbose) writefln("===\n%s===", prompt);
  if(addAssistant) prompt ~= format("<think>\nBudget: %d tokens\n", GEN_BUDGET);
  return(prompt);
}

// Condense history when KV pressure exceeds threshold. Returns true if condensed.
bool condense(ref Agent agent, float threshold = 0.60f, size_t keepTurns = 4) {
  if (agent.kvPos < cast(size_t)(llama_n_ctx_seq(agent.ctx) * threshold)) return false;

  if (agent.id == 0) writeln("[condense] KV pressure, summarizing history...");
  auto sysMsg = agent.history[0];
  auto tail = agent.history.length > keepTurns ? agent.history[$ - keepTurns .. $] : [];
  auto head = agent.history.length > keepTurns ? agent.history[1 .. $ - keepTurns] : agent.history[1 .. $];
  string summary;
  synchronized(agent.swarm.summaryLock) summary = agent.summary.summarize(head);
  agent.history = [sysMsg, llama_chat_message(toStringz("assistant"), toStringz(summary))] ~ tail;
  agent.kvMsgs = 0;
  if (agent.id == 0) writefln("[condense] Done. ~%d chars.", summary.length);
  return true;
}

// Process text (with optional images) and eval into KV cache, updating kvPos
bool processNow(ref Agent agent, string text, bool add = true, bool parse = true) {
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  scope(exit) mtmd_input_chunks_free(chunks);

  if(agent.verbose) writefln("[DEBUG] %d bmps, text contains %d markers", agent.bitmaps.length, text.count("<__media__>"));

  // Tokenize text & Images
  mtmd_input_text input = { text: text.toStringz(), text_len: text.length, add_special: add, parse_special: parse };
  auto t0 = MonoTime.currTime;
  auto t = mtmd_tokenize(agent.vision, chunks, &input, agent.bitmaps.ptr, agent.bitmaps.length);

  // Evaluate into KV cache, only when tokenization succeeded
  auto r = (t != 0) ? t : mtmd_helper_eval_chunks(agent.vision, agent.ctx, chunks, agent.kvPos, agent.seq, llama_n_batch(agent.ctx), true, &agent.kvPos);
  // if(agent.verbose)
  if (agent.id == 0) writefln("prefill: %d tok, %d ms", chunks.nTokens, (MonoTime.currTime - t0).total!"msecs");

  foreach(ref msg; agent.history) { msg.content = toStringz(fromStringz(msg.content).replace("<__media__>", "[media]")); }
  foreach(bmp; agent.bitmaps) mtmd_bitmap_free(bmp);
  agent.bitmaps = [];
  return(r == 0);
}

// Add non-thinking part of the response to history
string clean(ref Agent agent, llama_token[] tokens) {
  auto noThink = agent.detokenize(tokens).clean();
  agent.history ~= llama_chat_message(toStringz("assistant"), toStringz(noThink));
  // Close the assistant message in the KV cache, 0 forces a full prefill
  agent.kvMsgs = agent.process("<|im_end|>\n", false) ? agent.history.length : 0;
  return(noThink);
}

// Process text (with optional images) into the sequence of the agent, on the scheduler thread
bool process(ref Agent agent, string text, bool add = true, bool parse = true) {
  auto job = new Job(&agent);
  job.text = text; job.add = add; job.parse = parse;
  return(agent.swarm.submit(job).ok);
}

// Clear the KV-cache of the agent
void clear(ref Agent agent) {
  auto job = new Job(&agent);
  job.clear = true;
  agent.swarm.submit(job);
}

// Evaluate text into the sequence of the agent, then generate a reponse. Returns false when evaluating the text failed
bool generate(ref Agent agent, out llama_token[] tokens, string text = "", bool verbose = true, bool time = true) {
  auto job = new Job(&agent);
  job.text = text; job.add = false; job.generate = true; job.stream = verbose;
  agent.swarm.submit(job);
  tokens = job.response;
  if (verbose) {
    if (time) { writef("\n===[%.1f tok/s, %d tok, sample %d ms, decode %d ms]", tokens.length * 1e6 / job.usTotal, tokens.length, job.usSample / 1000, job.usDecode / 1000); }
    write("\n"); stdout.fflush();
  }
  return(job.ok);
}
