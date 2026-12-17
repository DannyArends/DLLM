/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module role;

import includes;
import utils;

import model : candidateSampling, context, embedding, LlamaModel, load, mCpu, mGpu;
import tools : buildJsonGrammar;

enum string samplingFmt = "[sampling] %s";

/// How a role samples
struct Sampling {
  float temperature = 0.7f;       /// Free text
  float repeatPenalty = 1.0f;     /// 1.0 is off
  int repeatWindow = 64;          /// Tokens the repeat penalty looks back over
  bool tools = false;             /// Tool call samplers and their grammar
  float toolTemperature = 0.3f;   /// Tool call guess and strict samplers
  int candidates = 0;             /// The GPU keeps the best N tokens per position, 0 samples on the CPU only
}

/// A job for a loaded model: which files fill it, where it runs and how it samples
struct Role {
  string name;                    /// "thinker", "summarizer", "embedder", or any name you add
  string[] files;                 /// The GGUF, and its vision projector if it has one
  bool gpu = true;                /// GPU or CPU
  uint window = 32768;            /// Tokens per sequence
  uint batch = 1024;              /// Tokens per batch
  bool kvOnGpu = true;            /// Keep the KV cache on the GPU
  bool embeds = false;            /// Vectors instead of text
  Sampling sampling;              /// How the role samples
}

/** The role with a given name */
const(Role) named(const Role[] roles, string name) {
  foreach(role; roles) { if(role.name == name) return(role); }
  throw new Exception(format("No role named '%s'", name));
}

/** The sampler chains of a sampling profile, and the GPU candidates when it asks for them */
void createSamplers(ref LlamaModel model, const Sampling s) {
  if(s.repeatPenalty != 1.0f) {
    auto penalties = llama_sampler_init_penalties(llama_vocab_n_tokens(model.vocab), s.repeatWindow,
                                                  s.repeatPenalty, 0.0f, 0.0f);
    llama_sampler_chain_add(model.prose, penalties);
  }
  llama_sampler_chain_add(model.prose, llama_sampler_init_temp(s.temperature));
  llama_sampler_chain_add(model.prose, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  if(s.tools) {  // A guess without the grammar, and the strict one that has it
    model.toolGrammar = llama_sampler_init_grammar(model.vocab, buildJsonGrammar().toStringz(), "root");
    llama_sampler_chain_add(model.toolGuess, llama_sampler_init_temp(s.toolTemperature));
    llama_sampler_chain_add(model.toolGuess, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    llama_sampler_chain_add(model.toolStrict, llama_sampler_init_temp(s.toolTemperature));
    llama_sampler_chain_add(model.toolStrict, model.toolGrammar);
    llama_sampler_chain_add(model.toolStrict, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  }
  if(s.candidates > 0) {
    writefln(samplingFmt, model.candidateSampling(s.candidates) ? "candidates from the GPU" : "CPU");
  }
}

/** Load the model that fills a role, with the sampler chains the role asks for */
LlamaModel loadRole(const Role role) {
  const(char)*[] paths;
  foreach(file; role.files) { paths ~= file.toStringz; }
  auto cp = role.embeds ? embedding(role.batch) : context(role.window, role.batch, GGML_TYPE_Q8_0, role.kvOnGpu);
  auto model = load(paths, role.gpu ? mGpu() : mCpu(), cp);
  if(!role.embeds) { model.createSamplers(role.sampling); }
  return(model);
}

