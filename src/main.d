/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module main;

import includes;
import utils;

import agent : Agent, condense, prompt, process, generate, clean, clear;
import files : memento;
import model : free;
import rag : RAG, load, save;
import role : loadRole, named, Role, Sampling;
import sandbox : ensurePythonImage;
import summary : Summary;
import tools : toolsToJSON, parse, execute;
import time : currentDate;

enum string prefillFmt = "prefill: %d tok, %d ms";
enum string toolsFmt = "tools: %d ms";
enum string sessionFmt = "[speed] prefill %d tok in %.1f s | generate %d tok in %.1f s (sample %.1f s, decode %.1f s) | tools %.1f s";

/// Which model does which job, and how it samples
immutable Role[] ROLES = [
  Role(name: "thinker", files: ["../LLMs/Qwen3.5-4B-Q4_K_M.gguf", "../LLMs/mmproj-Qwen3.5-4B-F16.gguf"],
       sampling: Sampling(temperature: 0.7f, repeatPenalty: 1.1f, tools: true, candidates: 256)),
  Role(name: "summarizer", files: ["../LLMs/qwen2.5-0.5b-instruct-q4_k_m.gguf"], kvOnGpu: false,
       sampling: Sampling(temperature: 0.3f)),
  Role(name: "embedder", files: ["../LLMs/nomic-embed-text-v1.5.Q4_K_M.gguf"], gpu: false, embeds: true)
];

int main(string[] args) {
  // Initialize Llama and set UTF-8 console output
  llama_backend_init();
  scope (exit) { llama_backend_free(); }
  setupConsole();

  // Load the models by role
  auto summary = loadRole(ROLES.named("summarizer"));
  scope (exit) { summary.free(); }
  auto embed = loadRole(ROLES.named("embedder"));
  scope (exit) { embed.free(); }
  auto model = loadRole(ROLES.named("thinker"));
  scope (exit) { model.free(); }
 
  // Agent structure and RAG
  auto agent = Agent(model: model, chat : llama_model_chat_template(model, null),
                rag : RAG(model : embed), 
                summary : Summary(model : summary, chat: llama_model_chat_template(summary, null)) );
  scope (exit) {
    auto s = agent.time;
    writefln(sessionFmt, s.nPrefill, s.usPrefill / 1e6, s.nGenerate, (s.usSample + s.usDecode) / 1e6, s.usSample / 1e6, s.usDecode / 1e6, s.usTools / 1e6);
    utils.free(agent);
  }
  agent.ensurePythonImage();
  writefln(samplingFmt, model.candidateSampling() ? "candidates from the GPU" : "CPU");
  agent.rag.load("data/RAG.bin");
  scope(exit) agent.rag.save("data/RAG.bin");

  // Add the system prompt with tools
  agent.history ~= llama_chat_message(toStringz("system"),
                                      toStringz(format(readText("templates/AGENT.md"),
                                      currentDate(),
                                      toolsToJSON(),
                                      memento.readText())));
  agent.kvMsgs = agent.process(agent.prompt(false)) ? agent.history.length : 0;

  // Oneshot or interactive mode ?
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
  return(0);
}
