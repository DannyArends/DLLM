/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module engine;

import includes;
import utils;

import core.sync.condition : Condition;
import core.sync.mutex : Mutex;
import core.thread : Thread;

import chat : ToolCalls;
import model : detokenize, LlamaModel, sample, setRow, tokenize, tokenOf;

/// A request to the engine, it runs on the thread of the engine while the submitting thread waits
final class Job {
  LlamaModel model;               /// Whose vocabulary, sampler chains and vision projector the job uses
  llama_seq_id seq = 0;           /// Sequence to evaluate into
  llama_pos pos = 0;              /// Position in the sequence, moves on while the job runs
  bool clear = false;             /// Remove the sequence from the KV cache first
  string text;                    /// Text to evaluate into the sequence, can be empty
  bool add = true;                /// Add special tokens when evaluating the text
  bool parse = true;              /// Parse special tokens in the text
  mtmd_bitmap*[] bitmaps;         /// Images the text refers to, freed by the engine
  bool generate = false;          /// Generate a response after evaluating the text
  bool stream = false;            /// Print the tokens while they are generated
  size_t limit = 0;               /// Maximum number of tokens to generate, 0 is until the sequence is full
  llama_token[] candidates;       /// Instead of generating, score these tokens after the text
  float[] scores;                 /// Logits of the candidates
  bool ok = true;                 /// False when evaluating the text failed
  bool done = false;              /// Set by the engine, guarded by its mutex
  llama_token[] response;         /// The generated tokens
  size_t nTokens = 0;             /// Number of tokens evaluated from the text
  llama_token im_start;           /// Start token of a chat turn, generation stops at it
  size_t maxTokens = 0;           /// Maximum number of tokens to generate
  ToolCalls calls;                /// Tool calls in the generated text
  long usEval = 0;                /// Time spent evaluating the text
  long usSample = 0;              /// Time spent sampling
  long usDecode = 0;              /// Time spent in batched decodes this job took part in
  long usTotal = 0;               /// Time from the first sample until the job finished
  MonoTime t0;                    /// Start of the generation

  this(LlamaModel model) { this.model = model; }
}

/// Owns a llama context and runs on a thread of its own, the jobs of all agents on that context are served from here
final class Engine : Thread {
  llama_context* ctx;             /// The context, only used by the engine thread
  Mutex mutex;                    /// Guards pending, stop, busy and the done flag of the jobs
  Condition cond;                 /// Signalled when work arrives, a job is done or a sequence is free
  Job[] pending;                  /// Submitted jobs that have not been started
  bool stop = false;              /// Set to end the engine thread
  Job[] active;                   /// Jobs generating, only used by the engine thread
  llama_batch batch;              /// One token per sequence, only used by the engine thread
  bool[] busy;                    /// Sequences in use, the holder of a sequence is the only one that uses it
  size_t[] stepsAt;               /// Number of batched decodes by the number of jobs in the batch
  long[] usAt;                    /// Time spent in batched decodes by the number of jobs in the batch

  // Create the engine, it runs from the moment start() is called
  this(LlamaModel model) {
    super(&run);
    ctx = model.ctx;
    mutex = new Mutex();
    cond = new Condition(mutex);
    busy = new bool[llama_n_seq_max(ctx)];
    stepsAt = new size_t[busy.length + 1];
    usAt = new long[busy.length + 1];
    batch = llama_batch_init(llama_n_seq_max(ctx), 0, 1);
  }

  // Submit a job and wait until the engine is done with it
  Job submit(Job job) {
    mutex.lock(); scope(exit) mutex.unlock();
    pending ~= job;
    cond.notifyAll();
    while(!job.done) cond.wait();
    return(job);
  }

  // Take a free sequence, waits while all of them are in use
  llama_seq_id acquire() {
    mutex.lock(); scope(exit) mutex.unlock();
    while(true) {
      foreach(seq, ref used; busy) { if(!used) { used = true; return(cast(llama_seq_id)seq); } }
      cond.wait();
    }
  }

  // Give a sequence back, its KV cache must be cleared first
  void release(llama_seq_id seq) {
    mutex.lock(); scope(exit) mutex.unlock();
    busy[seq] = false;
    cond.notifyAll();
  }

  enum string statsFmt = "[engine] %d jobs per decode: %d steps, %.1f ms per step, %.1f tok/s";

  // End the engine thread, and free its batch
  void shutdown() {
    mutex.lock();
    stop = true;
    cond.notifyAll();
    mutex.unlock();
    if(isRunning) join();
    foreach(jobs, steps; stepsAt) {
      if(steps > 0) writefln(statsFmt, jobs, steps, usAt[jobs] / 1000.0 / steps, jobs * steps * 1e6 / usAt[jobs]);
    }
    llama_batch_free(batch);
  }

  // The engine loop: begin submitted jobs, then advance all generating jobs by one token
  private void run() {
    Job[] starting;
    try {
      while(true) {
        mutex.lock();
        while(!stop && pending.length == 0 && active.length == 0) cond.wait();
        if(stop && pending.length == 0 && active.length == 0) { mutex.unlock(); return; }
        starting = pending;
        pending = [];
        mutex.unlock();
        foreach(job; starting) begin(job);
        if(active.length > 0) step();
      }
    } catch (Throwable e) {
      writefln("[engine] failed: %s", e.msg);
      mutex.lock(); scope(exit) mutex.unlock();
      foreach(job; starting ~ pending ~ active) { if(!job.done) { job.ok = false; job.done = true; } }
      starting = []; pending = []; active = [];
      cond.notifyAll();
    }
  }

  // Evaluate the text of a job, then generate from the logits that follow it or score the candidates
  private void begin(Job job) {
    if(job.clear) { llama_memory_seq_rm(llama_get_memory(ctx), job.seq, -1, -1); job.pos = 0; }
    if(job.text.length > 0) {
      auto t0 = MonoTime.currTime;
      job.ok = job.model.vision is null ? evalText(job) : evalChunks(job);
      job.usEval = (MonoTime.currTime - t0).total!"usecs";
    }
    if(!job.ok || (!job.generate && job.candidates.length == 0)) return(finish(job));
    if(job.candidates.length > 0) { job.scores = score(job); return(finish(job)); }
    job.im_start = job.model.tokenOf();
    job.maxTokens = llama_n_ctx_seq(ctx) - job.pos;
    if(job.limit > 0 && job.limit < job.maxTokens) job.maxTokens = job.limit;
    job.t0 = MonoTime.currTime;
    auto ts = MonoTime.currTime;
    auto token = job.model.sample(-1, job.calls.inside);
    job.usSample += (MonoTime.currTime - ts).total!"usecs";
    if(job.maxTokens > 0 && accept(job, token)) { active ~= job; } else { finish(job); }
  }

  // Evaluate text and images with the vision projector of the model
  private bool evalChunks(Job job) {
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    scope(exit) mtmd_input_chunks_free(chunks);
    mtmd_input_text input = { text: job.text.toStringz(), text_len: job.text.length, add_special: job.add, parse_special: job.parse };
    auto t = mtmd_tokenize(job.model.vision, chunks, &input, job.bitmaps.ptr, job.bitmaps.length);
    job.nTokens = chunks.nTokens;
    auto r = (t != 0) ? t : mtmd_helper_eval_chunks(job.model.vision, ctx, chunks, job.pos, job.seq, llama_n_batch(ctx), true, &job.pos);
    foreach(bmp; job.bitmaps) mtmd_bitmap_free(bmp);
    return(r == 0);
  }

  // Evaluate text in batches, for models without a vision projector
  private bool evalText(Job job) {
    auto tokens = job.model.tokenize(job.text, job.add, job.parse);
    job.nTokens = tokens.length;
    int nBatch = llama_n_batch(ctx);
    llama_batch rows = llama_batch_init(nBatch, 0, 1);
    scope(exit) llama_batch_free(rows);
    for(size_t offset = 0; offset < tokens.length; offset += nBatch) {
      auto chunk = tokens[offset .. min(offset + nBatch, tokens.length)];
      foreach(i, token; chunk) { rows.setRow(i, token, job.pos + cast(int)i, job.seq, offset + i == tokens.length - 1); }
      rows.n_tokens = cast(int)chunk.length;
      if(llama_decode(ctx, rows) != 0) return(false);
      job.pos += cast(llama_pos)chunk.length;
    }
    return(true);
  }

  // The logits of the candidate tokens at the end of the text
  private float[] score(Job job) {
    auto logits = llama_get_logits_ith(ctx, -1);
    int nVocab = llama_vocab_n_tokens(job.model.vocab);
    return(job.candidates.map!(t => (t >= 0 && t < nVocab) ? logits[t] : -float.max).array);
  }

  // Decode the last token of every generating job in one batch, then sample the next token of each
  private void step() {
    foreach(row, job; active) { batch.setRow(row, job.response[$ - 1], job.pos + cast(int)job.response.length - 1, job.seq); }
    batch.n_tokens = cast(int)active.length;
    auto td = MonoTime.currTime;
    bool ok = llama_decode(ctx, batch) == 0;
    llama_synchronize(ctx);
    long usDecode = (MonoTime.currTime - td).total!"usecs";
    stepsAt[active.length]++; usAt[active.length] += usDecode;

    Job[] next;
    foreach(row, job; active) {
      job.usDecode += usDecode;
      if(!ok || job.response.length >= job.maxTokens) { finish(job); continue; }
      auto ts = MonoTime.currTime;
      auto token = job.model.sample(cast(int)row, job.calls.inside);
      job.usSample += (MonoTime.currTime - ts).total!"usecs";
      if(accept(job, token)) { next ~= job; } else { finish(job); }
    }
    active = next;
  }

  // Add a sampled token to the response of a job, false when the response is complete
  private bool accept(Job job, llama_token token) {
    if(llama_vocab_is_eog(job.model.vocab, token)) return(false);
    if(job.im_start != LLAMA_TOKEN_NULL && token == job.im_start) return(false);
    job.response ~= token;
    string piece = job.model.detokenize([token]);
    if(job.stream) { write(piece); if(job.response.length % 20 == 1) stdout.fflush(); }
    if(job.calls.feed(piece) && job.model.json) llama_sampler_reset(job.model.json);
    return(true);
  }

  // Complete a job, the response is now part of the sequence
  private void finish(Job job) {
    job.pos += cast(llama_pos)job.response.length;
    if(job.generate) job.usTotal = (MonoTime.currTime - job.t0).total!"usecs";
    mutex.lock(); scope(exit) mutex.unlock();
    job.done = true;
    cond.notifyAll();
  }
}
