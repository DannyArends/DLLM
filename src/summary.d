/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module summary;

import includes;
import utils;

import engine : Engine, Job;
import model : detokenize, LlamaModel, render;

struct Summary {
  LlamaModel model;               /// Model pointer
  const(char)* chat;              /// Chat template for this model
  Engine engine;                  /// Engine that owns the context of the model
  alias model this;
}

enum string summaryFmt = "[summary] process: %.1fs, generate: %.1fs";

// Summarize a slice of chat history into a single condensed string, uses the summary model's own chat template and context.
// The KV cache of the summary model is cleared first to avoid state leakage.
string summarize(ref Summary summary, llama_chat_message[] history) {
  // Flatten history into plain text for the summarization prompt
  auto msgs = appender!string;
  foreach(msg; history) {
    if(fromStringz(msg.role) == "tool") continue;  // skip tool results
    msgs ~= format("[%s]: %s\n", fromStringz(msg.role), fromStringz(msg.content));
  }

  llama_chat_message[] msgHistory = [
    chatMessage("system", readText("templates/SUMMARY.md")),
    chatMessage("user", msgs.data)
  ];

  auto job = new Job(summary.model);
  job.seq = summary.engine.acquire();  // One summary at a time, the others wait for the sequence
  scope(exit) summary.engine.release(job.seq);
  job.text = render(summary.chat, msgHistory, true);  // Apply the summary model's own chat template
  job.add = false; job.parse = false; job.clear = true; job.generate = true; job.limit = 4096;
  summary.engine.submit(job);
  writefln(summaryFmt, job.usEval / 1e6, job.usTotal / 1e6);
  return summary.detokenize(job.response);
}
