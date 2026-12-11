/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module agent;

import includes;
import utils;

import chat : IM_END;
import engine : Engine, Job;
import model : clean, detokenize, LlamaModel, render, tokenize;
import rag : RAG;
import summary : Summary, summarize;

enum size_t GEN_BUDGET = 2048;  /// Tokens reserved for the model's next response, also told to the model

struct Agent {
  LlamaModel model;               /// LlamaModel used for the Agent
  const(char)* chat;              /// Chat template
  llama_chat_message[] history;   /// Message history
  mtmd_bitmap*[] bitmaps;         /// Bitmaps loaded for the next job
  string[] tmp;                   /// List of tmp files to be cleaned on exit
  llama_pos kvPos = 0;            /// Current Key-Value cache position (in tokens)
  size_t kvMsgs = 0;              /// Number of history messages the KV cache currently represents
  llama_seq_id seq = 0;           /// Sequence of the agent in the shared context, 0 is the master that talks to the user
  RAG rag;                        /// Retrieval-Augmented Generation model
  Summary summary;                /// Summary model
  Engine engine;                  /// Engine that owns the llama context
  string subPrompt;               /// System prompt of the sub-agents
  bool running = true;            /// Is the agent running (false = OneShot)
  bool verbose = false;           /// verbose output
  alias model this;

  bool master() const { return(seq == 0); }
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
  if(agent.kvPos < cast(size_t)(llama_n_ctx_seq(agent.ctx) * threshold)) return false;

  if(agent.master) writeln("[condense] KV pressure, summarizing history...");
  auto sysMsg = agent.history[0];
  auto tail = agent.history.length > keepTurns ? agent.history[$ - keepTurns .. $] : [];
  auto head = agent.history.length > keepTurns ? agent.history[1 .. $ - keepTurns] : agent.history[1 .. $];
  string summary = agent.summary.summarize(head);
  agent.history = [sysMsg, chatMessage("assistant", summary)] ~ tail;
  agent.kvMsgs = 0;
  if(agent.master) writefln("[condense] Done. ~%d chars.", summary.length);
  return true;
}

enum string debugFmt = "[DEBUG] %d bmps, text contains %d markers";
enum string prefillFmt = "prefill: %d tok, %d ms";

// Run a job on the engine for the sequence of the agent, the position and the media markers in the history follow the job
Job run(ref Agent agent, Job job) {
  job.seq = agent.seq; job.pos = agent.kvPos; job.bitmaps = agent.bitmaps;
  if(agent.verbose) writefln(debugFmt, job.bitmaps.length, job.text.count("<__media__>"));
  agent.bitmaps = [];
  agent.engine.submit(job);
  agent.kvPos = job.pos;
  if(job.bitmaps.length > 0) foreach(ref msg; agent.history) { msg.content = toStringz(fromStringz(msg.content).replace("<__media__>", "[media]")); }
  if(agent.master && job.text.length > 0) writefln(prefillFmt, job.nTokens, job.usEval / 1000);
  return(job);
}

// Process text (with optional images) into the sequence of the agent
bool process(ref Agent agent, string text, bool add = true, bool parse = true) {
  auto job = new Job(agent.model);
  job.text = text; job.add = add; job.parse = parse;
  return(agent.run(job).ok);
}

// Add non-thinking part of the response to history
string clean(ref Agent agent, llama_token[] tokens) {
  auto noThink = agent.detokenize(tokens).clean();
  agent.history ~= chatMessage("assistant", noThink);
  // Close the assistant message in the KV cache, 0 forces a full prefill
  agent.kvMsgs = agent.process(IM_END ~ "\n", false) ? agent.history.length : 0;
  return(noThink);
}

// Clear the KV-cache of the agent
void clear(ref Agent agent) {
  auto job = new Job(agent.model);
  job.clear = true;
  agent.run(job);
  agent.kvMsgs = 0;
}

enum string timingFmt = "\n===[%.1f tok/s, %d tok, sample %d ms, decode %d ms]";

// Evaluate text into the sequence of the agent, then generate a reponse. Returns false when evaluating the text failed
bool generate(ref Agent agent, out llama_token[] tokens, string text = "", bool verbose = true, bool time = true) {
  auto job = new Job(agent.model);
  job.text = text; job.add = false; job.generate = true; job.stream = verbose;
  agent.run(job);
  tokens = job.response;
  if(time)
    writef(timingFmt, tokens.length * 1e6 / job.usTotal, tokens.length, job.usSample / 1000, job.usDecode / 1000);
  if(verbose) { write("\n"); stdout.fflush(); }
  return(job.ok);
}

// The logits of candidate tokens at the end of a text
float[] score(ref Agent agent, string text, llama_token[] candidates) {
  auto job = new Job(agent.model);
  job.text = text; job.candidates = candidates;
  return(agent.run(job).scores);
}
