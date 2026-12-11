/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module main;

import includes;
import utils;

import agent : Agent, condense, prompt, process;
import classify : classify, Verdict;
import rag : RAG, load, save;
import files : memento;
import summary : Summary;
import model : agentSamplers, embedding, context, free, freeSession, load, loadWeights, mCpu, mGpu, session;
import sandbox : ensurePythonImage;
import engine : Engine;
import loop : turn;
import time : currentDate;
import tools : toolsToJSON, buildJsonGrammar;

enum size_t MAX_AGENTS = 4;  /// Agents running at the same time: the master and its sub-agents

/** The system prompt of an agent, with the tools it can use as JSON */
string systemPrompt(string tools) {
  return(format(readText("templates/AGENT.md"), currentDate(), tools, memento.readText()));
}

int main(string[] args) {
  // Initialize Llama and set UTF-8 console output
  llama_backend_init();
  scope (exit) { llama_backend_free(); }
  setupConsole();

  // CPU: Summary model with low temp sampler
  auto summary = load(["../LLMs/qwen2.5-0.5b-instruct-q4_k_m.gguf"], mGpu(), context(32768, 1024, GGML_TYPE_Q8_0, false));
  scope (exit) { summary.free(); }
  llama_sampler_chain_add(summary.sampler, llama_sampler_init_temp(0.3f));
  llama_sampler_chain_add(summary.sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  auto summaryEngine = new Engine(summary);
  scope (exit) { summaryEngine.shutdown(); }
  summaryEngine.start();

  // CPU: Embedding RAG model
  auto embed = load(["../LLMs/nomic-embed-text-v1.5.Q4_K_M.gguf"], mCpu(), embedding(1024));
  scope (exit) { embed.free(); }

  // GPU: Agentic thinking model weights, shared by all agent sessions
  auto weights = loadWeights(["../LLMs/Qwen3.5-4B-Q4_K_M.gguf", 
                              "../LLMs/mmproj-Qwen3.5-4B-F16.gguf"], mGpu());
  scope (exit) { weights.free(); }

  // Agent session with its own context and sampler chains (4096 / 8192 / 16384 [X] / 32768)
  auto model = weights.session(context(MAX_AGENTS * 32768, 1024, GGML_TYPE_Q8_0, true, MAX_AGENTS));
  scope (exit) { model.freeSession(); }
  model.agentSamplers(buildJsonGrammar());
  auto engine = new Engine(model);
  scope (exit) { engine.shutdown(); }
  engine.start();

  // Agent structure and RAG, the sub-agents get the system prompt without the tools only the master uses
  auto agent = Agent(model: model, chat : llama_model_chat_template(model, null),
                rag : new RAG(embed),
                summary : Summary(model : summary, chat: llama_model_chat_template(summary, null), engine : summaryEngine),
                engine : engine, seq : engine.acquire(), subPrompt : systemPrompt(toolsToJSON(["spawnAgent", "writeMemento"])));
  scope (exit) { utils.free(agent); }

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
  agent.rag.load("data/RAG.bin");
  scope(exit) agent.rag.save("data/RAG.bin");

  // Add the system prompt with tools
  agent.history ~= chatMessage("system", systemPrompt(toolsToJSON()));
  agent.process(agent.prompt(false));
  agent.kvMsgs = agent.history.length;

  // Oneshot or interactive mode ?
  agent.running = !(args.length > 1);
  string user = !agent.running ? args[($-1)] : "";
  do {
    if (agent.running) {
      writef("=== You [%.1f/%.1fkb]: ", agent.kvPos / 1024f, llama_n_ctx_seq(agent.ctx) / 1024f); stdout.fflush();
      user = readln().strip();
      if (user == "" || user == "exit" || user == "quit") break;
    }
    agent.history ~= chatMessage("user", user);
    agent.condense();
    agent.turn();
  } while(agent.running);
  return(0);
}
