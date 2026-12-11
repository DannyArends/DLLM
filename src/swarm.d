/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module swarm;

import includes;
import utils;

import core.sync.condition : Condition;
import core.sync.mutex : Mutex;
import core.thread : Thread;

import agent : Agent, processNow;
import model : detokenize, LlamaModel, tokenOf;

enum size_t MAX_TAG = "</tool_call>".length;  /// Longest tool call tag, the size of the tail kept to detect it

/// A request to the scheduler, run on its thread while the submitting thread waits
final class Job {
  Agent* agent;                   /// Agent the job runs for, it is only touched by the scheduler while its thread waits
  bool clear = false;             /// Remove the sequence of the agent from the KV cache first
  string text;                    /// Text to evaluate into the sequence, can be empty
  bool add = true;                /// Add special tokens when evaluating the text
  bool parse = true;              /// Parse special tokens in the text
  bool generate = false;          /// Generate a response after evaluating the text
  bool stream = false;            /// Print the tokens while they are generated
  bool ok = true;                 /// False when evaluating the text failed
  bool done = false;              /// Set by the scheduler, guarded by the mutex of the swarm
  llama_token[] response;         /// The generated tokens
  llama_token im_start;           /// Start token of a chat turn, generation stops at it
  size_t maxTokens = 0;           /// Maximum number of tokens that fit in the sequence
  string tBuf;                    /// Tail of the generated text, used to find tool call tags
  bool inToolCall = false;        /// Currently inside a tool call
  long usSample = 0;              /// Time spent sampling
  long usDecode = 0;              /// Time spent in batched decodes this job took part in
  long usTotal = 0;               /// Time from the first sample until the job finished
  MonoTime t0;                    /// Start of the generation

  this(Agent* agent) { this.agent = agent; }
}

/// Scheduler thread that owns the llama context, jobs of all agents are served from here
final class Swarm {
  LlamaModel model;               /// Model with the shared context
  Mutex mutex;                    /// Guards pending, stop and the done flag of the jobs
  Condition cond;                 /// Signalled when work arrives or a job is done
  Job[] pending;                  /// Submitted jobs that have not been started
  bool stop = false;              /// Set to end the scheduler thread
  Job[] active;                   /// Jobs generating, only used by the scheduler thread
  llama_batch batch;              /// One token per sequence, only used by the scheduler thread
  Thread thread;                  /// The scheduler thread
  Agent proto;                    /// Prototype of the sub-agents, the parts they share with the master
  string grammar;                 /// GBNF grammar for the tool call sampler chains of the sub-agents
  string system;                  /// System prompt of the sub-agents
  Object summaryLock;             /// Monitor that serializes use of the summary model
  bool[] busy;                    /// Sequences in use, sequence 0 belongs to the master
  size_t started = 0;             /// Number of sub-agents started
  size_t[] stepsAt;               /// Number of batched decodes by the number of jobs in the batch
  long[] usAt;                    /// Time spent in batched decodes by the number of jobs in the batch

  /** Create the swarm and start its scheduler thread */
  this(LlamaModel model) {
    this.model = model;
    mutex = new Mutex();
    cond = new Condition(mutex);
    summaryLock = new Object();
    busy = new bool[llama_n_seq_max(model.ctx)];
    busy[0] = true;
    stepsAt = new size_t[busy.length + 1];
    usAt = new long[busy.length + 1];
    batch = llama_batch_init(llama_n_seq_max(model.ctx), 0, 1);
    thread = new Thread(&run);
    thread.start();
  }

  /** Submit a job and wait until the scheduler is done with it */
  Job submit(Job job) {
    mutex.lock(); scope(exit) mutex.unlock();
    pending ~= job;
    cond.notifyAll();
    while (!job.done) cond.wait();
    return(job);
  }

  /** Take a free sequence, waits while all of them are in use */
  llama_seq_id acquire() {
    mutex.lock(); scope(exit) mutex.unlock();
    while (true) {
      foreach (seq, ref used; busy) { if (!used) { used = true; return(cast(llama_seq_id)seq); } }
      cond.wait();
    }
  }

  /** Give a sequence back, its KV cache must be cleared first */
  void release(llama_seq_id seq) {
    mutex.lock(); scope(exit) mutex.unlock();
    busy[seq] = false;
    cond.notifyAll();
  }

  /** The number of the next sub-agent, the master is 0 */
  size_t newId() {
    mutex.lock(); scope(exit) mutex.unlock();
    return(++started);
  }

  /** End the scheduler thread, and free its batch */
  void shutdown() {
    mutex.lock();
    stop = true;
    cond.notifyAll();
    mutex.unlock();
    thread.join();
    foreach (jobs, steps; stepsAt) { if (steps > 0) writefln("[swarm] %d jobs per decode: %d steps, %.1f ms per step, %.1f tok/s", jobs, steps, usAt[jobs] / 1000.0 / steps, jobs * steps * 1e6 / usAt[jobs]); }
    llama_batch_free(batch);
  }

  // The scheduler loop: start submitted jobs, then advance all generating jobs by one token
  private void run() {
    Job[] starting;
    try {
      while (true) {
        mutex.lock();
        while (!stop && pending.length == 0 && active.length == 0) cond.wait();
        if (stop && pending.length == 0 && active.length == 0) { mutex.unlock(); return; }
        starting = pending;
        pending = [];
        mutex.unlock();
        foreach (job; starting) start(job);
        if (active.length > 0) step();
      }
    } catch (Throwable e) {
      writefln("[swarm] scheduler failed: %s", e.msg);
      mutex.lock(); scope(exit) mutex.unlock();
      foreach (job; starting ~ pending ~ active) { if (!job.done) { job.ok = false; job.done = true; } }
      starting = []; pending = []; active = [];
      cond.notifyAll();
    }
  }

  // Evaluate the text of a job, and when asked sample its first token from the logits of the evaluation
  private void start(Job job) {
    auto agent = job.agent;
    if (job.clear) { llama_memory_seq_rm(llama_get_memory(agent.ctx), agent.seq, -1, -1); agent.kvPos = 0; agent.kvMsgs = 0; }
    if (job.text.length > 0) job.ok = processNow(*agent, job.text, job.add, job.parse);
    if (!job.ok || !job.generate) return(finish(job));
    job.im_start = agent.model.tokenOf("<|im_start|>");
    job.maxTokens = llama_n_ctx_seq(agent.ctx) - agent.kvPos;
    job.t0 = MonoTime.currTime;
    auto ts = MonoTime.currTime;
    auto token = sample(job, -1);
    job.usSample += (MonoTime.currTime - ts).total!"usecs";
    if (job.maxTokens > 0 && accept(job, token)) { active ~= job; } else { finish(job); }
  }

  // Decode the last token of every generating job in one batch, then sample the next token of each
  private void step() {
    foreach (row, job; active) {
      batch.token[row] = job.response[$ - 1];
      batch.pos[row] = job.agent.kvPos + cast(int)job.response.length - 1;
      batch.n_seq_id[row] = 1;
      batch.seq_id[row][0] = job.agent.seq;
      batch.logits[row] = 1;
    }
    batch.n_tokens = cast(int)active.length;
    auto td = MonoTime.currTime;
    bool ok = llama_decode(model.ctx, batch) == 0;
    llama_synchronize(model.ctx);
    long usDecode = (MonoTime.currTime - td).total!"usecs";
    stepsAt[active.length]++; usAt[active.length] += usDecode;

    Job[] next;
    foreach (row, job; active) {
      job.usDecode += usDecode;
      if (!ok || job.response.length >= job.maxTokens) { finish(job); continue; }
      auto ts = MonoTime.currTime;
      auto token = sample(job, cast(int)row);
      job.usSample += (MonoTime.currTime - ts).total!"usecs";
      if (accept(job, token)) { next ~= job; } else { finish(job); }
    }
    active = next;
  }

  // Sample a token from the logits at idx, inside a tool call without the grammar first and only apply it to the full vocabulary when it rejects the token
  private llama_token sample(Job job, int idx) {
    auto agent = job.agent;
    if (agent.json && job.inToolCall) {
      auto token = llama_sampler_sample(agent.jsonFast, agent.ctx, idx);
      auto single = llama_token_data(token, 1.0f, 0.0f);
      auto candidates = llama_token_data_array(&single, 1, -1, false);
      llama_sampler_apply(agent.grammar, &candidates);
      if (candidates.data[0].logit == -float.infinity) { return(llama_sampler_sample(agent.json, agent.ctx, idx)); }
      llama_sampler_accept(agent.json, token);
      return(token);
    }
    return(llama_sampler_sample(agent.sampler, agent.ctx, idx));
  }

  // Add a sampled token to the response of a job, false when the response is complete
  private bool accept(Job job, llama_token token) {
    auto agent = job.agent;
    if (llama_vocab_is_eog(agent.vocab, token)) return(false);
    if (job.im_start != LLAMA_TOKEN_NULL && token == job.im_start) return(false);
    job.response ~= token;
    string strTok = agent.model.detokenize([token]);
    if (job.stream) { write(strTok); if (job.response.length % 20 == 1) stdout.fflush(); }
    job.tBuf ~= strTok;
    if (job.tBuf.length > MAX_TAG) job.tBuf = job.tBuf[$ - MAX_TAG .. $];
    if (!job.inToolCall && job.tBuf.endsWith("<tool_call>")) { job.inToolCall = true; job.tBuf = ""; }
    if (job.inToolCall && job.tBuf.endsWith("</tool_call>")) { job.inToolCall = false; job.tBuf = ""; llama_sampler_reset(agent.json); }
    return(true);
  }

  // Complete a job, the response is now part of the sequence of its agent
  private void finish(Job job) {
    job.agent.kvPos += cast(llama_pos)job.response.length;
    if (job.generate) job.usTotal = (MonoTime.currTime - job.t0).total!"usecs";
    mutex.lock(); scope(exit) mutex.unlock();
    job.done = true;
    cond.notifyAll();
  }
}
