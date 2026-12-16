/// Time per phase in microseconds, and the tokens handled in it
struct Timing {
  long usPrefill = 0;             /// Evaluating prompts into the KV cache
  long usSample = 0;              /// Sampling tokens
  long usDecode = 0;              /// Decoding generated tokens, includes the wait for the GPU
  long usTools = 0;               /// Running tools
  long usSwitch = 0;              /// First decode after a sampler switch, includes rebuilding the compute graph
  size_t nPrefill = 0;            /// Tokens evaluated into the KV cache
  size_t nGenerate = 0;           /// Tokens generated
}

