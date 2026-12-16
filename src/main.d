/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module main;

import includes;
import utils;

import agent : Agent, condense, prompt, process, generate, gpuSampling, clean, clear;
import classify : classify, Verdict;
import rag : RAG, load, save;
import files : memento;
import summary : Summary;
import model : load, mGpu, mCpu, context, embedding, free;
import tools : toolsToJSON, parse, buildJsonGrammar, execute;
import sandbox : ensurePythonImage;
import time : currentDate;

enum string prefillFmt = "prefill: %d tok, %d ms";
enum string toolsFmt = "tools: %d ms";
enum string samplingFmt = "[sampling] %s";
enum string sessionFmt = "[speed] prefill %d tok in %.1f s | generate %d tok in %.1f s (sample %.1f s, decode %.1f s) | tools %.1f s | sampler switches %.1f s";

int main(string[] args) {
  // Initialize Llama and set UTF-8 console output
  llama_backend_init();
  scope (exit) { llama_backend_free(); }
  setupConsole();

  // GPU: Summary model with low temp sampler
  auto summary = load(["../LLMs/qwen2.5-0.5b-instruct-q4_k_m.gguf"], mGpu(), context(32768, 1024, GGML_TYPE_Q8_0, false));
  scope (exit) { summary.free(); }
  llama_sampler_chain_add(summary.prose, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(summary.prose, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  // CPU: Embedding RAG model
  auto embed = load(["../LLMs/nomic-embed-text-v1.5.Q4_K_M.gguf"], mCpu(), embedding(1024));
  scope (exit) { embed.free(); }

  // GPU: Agentic thinking model & high temp sampler chain (4096 / 8192 / 16384 [X] / 32768)
  auto model = load(["../LLMs/Qwen3.5-4B-Q4_K_M.gguf", 
                     "../LLMs/mmproj-Qwen3.5-4B-F16.gguf"], mGpu(), context(32768, 1024, GGML_TYPE_Q8_0, true));
  scope (exit) { model.free(); }

  // Free text sampler
  llama_sampler_chain_add(model.prose, llama_sampler_init_penalties(llama_vocab_n_tokens(model.vocab), 64, 1.1f, 0.0f, 0.0f));
  llama_sampler_chain_add(model.prose, llama_sampler_init_temp(0.7f));
  llama_sampler_chain_add(model.prose, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  // Tool call samplers: a guess without the grammar, and the strict one that has it
  model.toolGrammar = llama_sampler_init_grammar(model.vocab, buildJsonGrammar().toStringz(), "root");
  llama_sampler_chain_add(model.toolGuess, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(model.toolGuess, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  llama_sampler_chain_add(model.toolStrict, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(model.toolStrict, model.toolGrammar);
  llama_sampler_chain_add(model.toolStrict, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  // Agent structure and RAG
  auto agent = Agent(model: model, chat : llama_model_chat_template(model, null),
                rag : RAG(model : embed), 
                summary : Summary(model : summary, chat: llama_model_chat_template(summary, null)) );
  scope (exit) {
    auto s = agent.time;
    writefln(sessionFmt, s.nPrefill, s.usPrefill / 1e6, s.nGenerate, (s.usSample + s.usDecode) / 1e6,
             s.usSample / 1e6, s.usDecode / 1e6, s.usTools / 1e6, s.usSwitch / 1e6);
    utils.free(agent);
  }
  // Classification mode: dub -- classify ["<state>" "<question>" "<optA>" "<optB>" ...]
  if (args.length > 1 && args[1] == "classify") {
    if (args.length >= 6) {                       // One-shot (quote multi-word options)
      auto opts = args[4 .. $];
      Verdict v = agent.classify(args[2], args[3], opts);
      writefln("%s (%.2f)", opts[v.index], v.confidence);
      return(0);
    }
    while (true) {                                // Interactive: blank/exit/quit to stop
      write("state: "); stdout.fflush(); auto state = readln().strip();
      if (state == "" || state == "exit" || state == "quit") break;
      write("question: "); stdout.fflush(); auto question = readln().strip();
      write("options: "); stdout.fflush(); auto opts = readln().strip().split(",").map!strip.array;
      if (opts.length < 2) { writeln("need >= 2 comma-separated options"); continue; }
      Verdict v = agent.classify(state, question, opts);
      writefln("=> %s (%.2f)\n", opts[v.index], v.confidence);
    }
    return(0);
  }

  agent.ensurePythonImage();
  agent.gpuReady = environment.get("DLLM_GPU_SAMPLING").length > 0;  // Experimental: set it to sample prose on the GPU
  agent.gpuSampling(true);
  writefln(samplingFmt, agent.gpuOn ? "prose on the GPU" : "CPU");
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
      writef("=== You [%.1f/%.1fkb]: ", agent.kvPos / 1024f, llama_n_ctx(agent.ctx) / 1024f); stdout.fflush();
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
