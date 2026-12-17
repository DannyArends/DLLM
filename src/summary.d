/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module summary;

import includes;
import utils;

import agent : Agent, clear, generate, process, render;
import model : detokenize, LlamaModel;

// Summarize a slice of chat history into a single condensed string, on a throw-away conversation of the summary model.
// Clears the summary model KV before to avoid state leakage.
string summarize(LlamaModel summarizer, llama_chat_message[] history) {
  auto agent = Agent(model: summarizer);
  agent.clear();

  // Flatten history into plain text for the summarization prompt
  auto msgs = appender!string;
  foreach (msg; history) {
    if (fromStringz(msg.role) == "tool") continue;  // skip tool results
    msgs ~= format("[%s]: %s\n", fromStringz(msg.role), fromStringz(msg.content));
  }

  agent.history = [
    llama_chat_message(toStringz("system"), toStringz(readText("templates/SUMMARY.md"))),
    llama_chat_message(toStringz("user"), toStringz(msgs.data))
  ];

  auto t0 = MonoTime.currTime;
  agent.process(render(agent.chat, agent.history, true), false, false);  // The summary model's own chat template
  writefln("[summary] process: %.1fs", (MonoTime.currTime - t0).total!"msecs" / 1000.0);
  auto t1 = MonoTime.currTime;
  auto tokens = agent.generate(false, false, 4096);
  writefln("[summary] generate: %.1fs", (MonoTime.currTime - t1).total!"msecs" / 1000.0);
  return agent.detokenize(tokens);
}

