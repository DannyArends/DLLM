/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module main;

import includes;
import utils;

import agent : Agent, condense, prompt, process, generate, clean, clear;
import harness : createAgent, Harness, initializeLlama, loadModels, Role, startup;
import tools : parse, execute;

enum string prefillFmt = "prefill: %d tok, %d ms";
enum string toolsFmt = "tools: %d ms";

/// Which model does which job, and how it samples
immutable Role[] ROLES = [
  Role(name: "thinker", files: ["../LLMs/Qwen3.5-4B-Q4_K_M.gguf", "../LLMs/mmproj-Qwen3.5-4B-F16.gguf"],
       repeatPenalty: 1.1f, tools: true, candidates: 256),
  Role(name: "summarizer", files: ["../LLMs/qwen2.5-0.5b-instruct-q4_k_m.gguf"], kvOnGpu: false, temperature: 0.3f),
  Role(name: "embedder", files: ["../LLMs/nomic-embed-text-v1.5.Q4_K_M.gguf"], gpu: false, embeds: true,
       window: 1024, kvOnGpu: false)
];

// Oneshot (the last argument is the task) or interactive mode, until the user quits
void run(ref Agent agent, string[] args) {
  agent.running = !(args.length > 1);
  string user = !agent.running ? args[($-1)] : "";
  do {
    if (agent.running) {
      writef("=== You [%.1f/%.1fkb]: ", agent.kvPos / 1024f, llama_n_ctx_seq(agent.ctx) / 1024f); stdout.fflush();
      user = readln().strip();
      if (user == "" || user == "exit" || user == "quit") break;
    }
    agent.history ~= llama_chat_message(toStringz("user"), toStringz(user));
    agent.condense();
    do { // Agent tool calling loop
      if(agent.kvMsgs == 0) agent.clear();
      auto kv0 = agent.kvPos;
      auto tp = MonoTime.currTime;
      if(!agent.process(agent.prompt(true, agent.kvMsgs), false)) { writeln("[ERROR] prompt evaluation failed"); agent.kvMsgs = 0; break; }
      writefln(prefillFmt, agent.kvPos - kv0, (MonoTime.currTime - tp).total!"msecs");
      auto tokens = agent.generate();
      auto response = agent.clean(tokens);
      auto tt = MonoTime.currTime;
      auto results = agent.execute(response.parse());
      agent.time.usTools += (MonoTime.currTime - tt).total!"usecs";
      if (results.length == 0) break;
      writefln(toolsFmt, (MonoTime.currTime - tt).total!"msecs");
      agent.history ~= llama_chat_message(toStringz("tool"), toStringz(results));
      agent.condense();
    } while(true);
  } while(agent.running);
}

// Main entry point to the program
int main(string[] args) {
  Harness harness;                                              /// Owns the models and the agent, frees them at the end
  harness.initializeLlama();                                    /// Initialize llama.cpp, silence its log, UTF-8 console
  harness.loadModels(ROLES);                                    /// The model of every role
  harness.createAgent("thinker");                               /// The agent, with its memory and summary model
  harness.startup();                                            /// Sandbox image, RAG index, system prompt
  harness.agent.run(args);                                      /// Oneshot or interactive mode
  return(0);
}

