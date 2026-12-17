/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module harness;

import includes;
import utils;

import agent : Agent, process, prompt;
import deletion : DeletionQueue;
import files : memento;
import model : candidateSampling, context, free, LlamaModel, load, mCpu, mGpu;
import rag : load, RAG, save;
import sandbox : ensurePythonImage;
import time : currentDate;
import tools : buildJsonGrammar, toolsToJSON;

enum string RAG_FILE = "data/RAG.bin";        /// Persisted RAG index
enum string sessionFmt = "[speed] prefill %d tok in %.1f s | generate %d tok in %.1f s (sample %.1f s, decode %.1f s)"
                         ~ " | tools %.1f s";

/// A job for a loaded model: which files fill it, where it runs and how it samples
struct Role {
  string name;                    /// "thinker", "summarizer", "embedder", or any name you add
  string[] files;                 /// The GGUF, and its vision projector if it has one
  bool gpu = true;                /// GPU or CPU
  uint window = 32768;            /// Tokens per sequence
  uint batch = 1024;              /// Tokens per batch
  bool kvOnGpu = true;            /// Keep the KV cache on the GPU
  bool embeds = false;            /// Vectors instead of text
  float temperature = 0.7f;       /// Free text temperature
  float repeatPenalty = 1.0f;     /// 1.0 is off
  bool tools = false;             /// Tool call samplers and their grammar
  int candidates = 0;             /// The GPU keeps the best N tokens per position, 0 samples on the CPU only
}

/// The host program: owns the models by role and the agent, and frees them in reverse order when it ends
struct Harness {
  DeletionQueue queue;          /// Cleanup of everything the harness created
  LlamaModel[string] models;    /// The loaded models by role name
  Agent agent;                  /// The agent

  @disable this(this);
  ~this() { queue.flush(); }    // Before the members are destroyed
}

// Add samplers to a chain
void add(llama_sampler* chain, llama_sampler*[] samplers...) { foreach(s; samplers) llama_sampler_chain_add(chain, s); }

// The sampler chains a role asks for, and the GPU candidates when it asks for them
void createSamplers(ref LlamaModel model, const Role role) {
  auto dist = llama_sampler_init_dist(LLAMA_DEFAULT_SEED);
  if(role.repeatPenalty != 1.0f) {
    model.prose.add(llama_sampler_init_penalties(llama_vocab_n_tokens(model.vocab), 64, role.repeatPenalty,
                                                 0.0f, 0.0f));
  }
  model.prose.add(llama_sampler_init_temp(role.temperature), dist);
  if(role.tools) {  // A guess without the grammar, and the strict one that has it
    model.toolGrammar = llama_sampler_init_grammar(model.vocab, buildJsonGrammar().toStringz(), "root");
    model.toolGuess.add(llama_sampler_init_temp(0.3f), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    model.toolStrict.add(llama_sampler_init_temp(0.3f), model.toolGrammar,
                         llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  }
  if(role.candidates > 0) {
    writefln("[sampling] %s", model.candidateSampling(role.candidates) ? "candidates from the GPU" : "CPU");
  }
}

// Load the model that fills a role, with the sampler chains the role asks for
LlamaModel loadRole(const Role role) {
  auto cp = context(role.window, role.batch, GGML_TYPE_Q8_0, role.kvOnGpu);
  if(role.embeds) { cp.embeddings = true; cp.n_outputs_max = 0; }
  auto model = load(role.files, role.gpu ? mGpu() : mCpu(), cp);
  if(!role.embeds) { model.createSamplers(role); }
  return(model);
}

// Initialize llama.cpp, silence its log and set UTF-8 console output
void initializeLlama(ref Harness harness) {
  llama_backend_init();
  setupConsole();
  harness.queue.add(() { llama_backend_free(); });
}

// Load the model of every role, whatever is loaded gets freed, even if a later one fails
void loadModels(ref Harness harness, const Role[] roles) {
  harness.queue.add(() { foreach(ref model; harness.models) { model.free(); } });
  foreach(role; roles) { harness.models[role.name] = loadRole(role); }
}

// The agent: the model of a role, with the embedder for its RAG and the summarizer, else its own model
void createAgent(ref Harness harness, string role) {
  auto model = harness.models[role];
  harness.agent = Agent(model: model, rag: RAG(model: harness.models["embedder"]),
                        summarizer: harness.models.get("summarizer", model));
  harness.queue.add(() { harness.agent.shutdown(); });
}

// Prepare the sandbox image and the RAG index, and prime the KV cache with the system prompt with tools
void startup(ref Harness harness) {
  harness.agent.ensurePythonImage();
  harness.agent.rag.load(RAG_FILE);
  harness.queue.add(() { harness.agent.rag.save(RAG_FILE); });  // Once loaded, a failed start must not overwrite it
  harness.agent.history ~= llama_chat_message(toStringz("system"),
                                              toStringz(format(readText("templates/AGENT.md"),
                                              currentDate(),
                                              toolsToJSON(),
                                              memento.readText())));
  harness.agent.kvMsgs = harness.agent.process(harness.agent.prompt(false)) ? harness.agent.history.length : 0;
}

// Report where the time went, and free the agent
void shutdown(ref Agent agent) {
  auto s = agent.time;
  writefln(sessionFmt, s.nPrefill, s.usPrefill / 1e6, s.nGenerate, (s.usSample + s.usDecode) / 1e6,
           s.usSample / 1e6, s.usDecode / 1e6, s.usTools / 1e6);
  utils.free(agent);
}

