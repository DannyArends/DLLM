/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module summary;

import includes;
import utils;

import agent : Agent, render;
import model : clean, decode, LlamaModel, tokenize, detokenize;

struct Summary {
  LlamaModel model;               /// Model pointer
  const(char)* chat;              /// Chat template for this model
  alias model this;
}

// Summarize a slice of chat history into a single condensed string.
// Uses the summary model's own chat template and context.
// Clears the summary model KV before and after to avoid state leakage.
string summarize(ref Summary summary, llama_chat_message[] history) {
  llama_memory_clear(llama_get_memory(summary.ctx), true);
  llama_pos pos = 0;

  // Flatten history into plain text for the summarization prompt
  auto msgs = appender!string;
  foreach (msg; history) {
    if (fromStringz(msg.role) == "tool") continue;  // skip tool results
    msgs ~= format("[%s]: %s\n", fromStringz(msg.role), fromStringz(msg.content));
  }

  llama_chat_message[] msgHistory = [
    llama_chat_message(toStringz("system"), toStringz(readText("templates/SUMMARY.md"))),
    llama_chat_message(toStringz("user"), toStringz(msgs.data))
  ];

  string prompt = render(summary.chat, msgHistory, true);  // Apply the summary model's own chat template

  auto t0 = MonoTime.currTime;
  summary.process(pos, prompt, false, false);
  writefln("[summary] process: %.1fs", (MonoTime.currTime - t0).total!"msecs" / 1000.0);
  auto t1 = MonoTime.currTime;
  auto tokens = summary.generate(pos);
  writefln("[summary] generate: %.1fs", (MonoTime.currTime - t1).total!"msecs" / 1000.0);
  return summary.detokenize(tokens);
}

// Tokenize and eval text into the summary model KV cache
bool process(ref Summary summary, ref llama_pos pos, string text, bool add = true, bool parse = true) {
  auto tokens = summary.tokenize(text, add, parse);
  if (tokens.length == 0) return true;

  int n_batch = llama_n_batch(summary.ctx);
  llama_batch_ext* batch = llama_batch_ext_init(summary.ctx);
  scope(exit) llama_batch_ext_free(batch);

  int offset = 0;
  while (offset < cast(int)tokens.length) {
    int chunk = cast(int)tokens.length - offset;
    if (chunk > n_batch) chunk = n_batch;

    llama_batch_ext_clear(batch);
    for (int i = 0; i < chunk; i++) {
      llama_pos at = pos + offset + i;
      llama_batch_ext_add_token(batch, 0, tokens[offset + i]);
      llama_batch_ext_set_pos(batch, i, &at);
      llama_batch_ext_set_output_logits(batch, i, offset + i == cast(int)tokens.length - 1);
    }
    if (llama_process(summary.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
    offset += chunk;
  }
  pos += cast(llama_pos)tokens.length;
  return true;
}

// Generate tokens from the summary model
llama_token[] generate(ref Summary summary, ref llama_pos pos, size_t maxTokens = 4096) {
  auto batch = llama_batch_ext_init(summary.ctx);
  scope(exit) llama_batch_ext_free(batch);

  llama_token[] response;
  for (size_t i = 0; i < maxTokens; i++) {
    auto token = llama_sampler_sample(summary.prose, summary.ctx, -1);
    if (llama_vocab_is_eog(summary.vocab, token)) break;
    response ~= token;
    if (!summary.decode(batch, token, pos + cast(int)response.length - 1)) break;
  }
  pos += cast(llama_pos)response.length;
  return response;
}

