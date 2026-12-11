/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module rag;

import includes;

import std.file : mkdirRecurse;
import std.path : dirName;

import model : detokenize, LlamaModel, tokenize;
import utils;

const uint RAG_MAGIC = 0xBA610002;
const size_t EMBED_MARGIN = 16;     /// Tokens reserved per chunk for the task prefix and special tokens

struct Chunk {
  string origin;                  /// Chunk origin (unknown, path, url)
  string text;                    /// Text
  string hash;                    /// Hash of text
  float[] embedding;              /// Text Embedding
}

final class RAG {
  LlamaModel model;               /// Model pointer
  Chunk[] index = [];             /// Chunk index, shared by all agents and guarded by the monitor of the RAG
  alias model this;

  this(LlamaModel model) { this.model = model; }
}

// Compute embeddings for tokens
float[] embed(RAG rag, llama_token[] tokens, string task) {
  auto pre = rag.tokenize(task ~ ": ", true, false);  // [CLS] prefix [SEP]
  auto full = pre[0 .. $ - 1] ~ tokens ~ pre[$ - 1 .. $];
  llama_batch batch = llama_batch_get_one(full.ptr, cast(int)full.length);
  if (llama_encode(rag.ctx, batch) != 0) { writeln("encode failed"); return []; }
  float* e = llama_get_embeddings_seq(rag.ctx, 0);
  if (e is null) { writeln("embeddings null"); return []; }
  return(e[0..llama_model_n_embd(rag)].dup);
}

// Ingest a document into the RAG using batchsize batches, shifted by 1/2 batchsize
size_t[2] ingest(RAG rag, string txt, string origin = "unknown", bool verbose = false) {
  synchronized(rag) {
  auto n_chunk = llama_n_batch(rag.ctx) - EMBED_MARGIN;
  llama_token[] all = rag.tokenize(txt, false);
  size_t nChunk = 0;
  for (size_t i = 0; i < all.length; i += n_chunk / 2) {
    auto tokens = all[i .. min(i + n_chunk, all.length)];
    auto text = rag.detokenize(tokens);
    auto hash = md5Of(text).toHexString().idup;
    if (rag.index.any!(c => c.hash == hash)) {
      if (verbose) writefln("skip ingestion of %d tokens with hash: %s", tokens.length, hash);
      continue;
    }
    rag.index ~= Chunk(origin, text, hash, rag.embed(tokens, "search_document"));
    nChunk++;
  }
  return([all.length, nChunk]);
  }
}

enum string ingestFmt = "%s '%s' (%d characters, %d tokens), ingested as %d chunks into RAG";

// Ingest text into the RAG, returns what the model gets to see: how much was ingested and as how many chunks
string ingestReport(RAG rag, string kind, string origin, string text) {
  auto n = rag.ingest(text, origin);
  return(format(ingestFmt, kind, origin, text.length, n[0], n[1]));
}

// Query the RAG
string[] query(RAG rag, string query, int topK = 3, bool verbose = false) {
  synchronized(rag) {
  float[] qEmbed = rag.embed(rag.tokenize(query, false), "search_query");
  auto scored = rag.index.map!(c => tuple(c.origin, c.text, cosineSimilarity(qEmbed, c.embedding))).array;
  auto ranked = scored.sort!((a, b) => a[2] > b[2]);
  if (verbose) { foreach(s; ranked.take(topK)) writefln("[RAG] score: %.4f origin: %s", s[2], s[0]); }
  return ranked.take(topK).map!(t => format("[%s] %s", t[0], t[1])).array;
  }
}

// Cosine similarity between vectors a and b
float cosineSimilarity(float[] a, float[] b) {
  float denom = sqrt(a.map!(x=>x*x).sum) * sqrt(b.map!(x=>x*x).sum);
  return denom == 0.0f ? 0.0f : dotProduct(a, b) / denom;
}

// Save the RAG
void save(RAG rag, string path, bool verbose = false) {
  synchronized(rag) {
  path.dirName.mkdirRecurse;  // Does nothing when it exists, a fresh checkout has no data/
  auto f = File(path, "wb");
  f.rawWrite((&RAG_MAGIC)[0..1]);
  ulong n = rag.index.length;
  f.rawWrite((&n)[0..1]);
  foreach (chunk; rag.index) {
    f.writeRAG(chunk.origin);
    f.writeRAG(chunk.text);
    f.writeRAG(chunk.hash);
    f.writeRAG(chunk.embedding);
  }
  if (verbose) writefln("[RAG] Saving %d chunks", rag.index.length);
  }
}

// Load the RAG
void load(RAG rag, string path, bool verbose = false) {
  synchronized(rag) {
  if (!exists(path)) return;
  auto f = File(path, "rb");
  uint magic; f.rawRead((&magic)[0..1]);
  if (magic != RAG_MAGIC) throw new Exception("Invalid or stale RAG file: " ~ path);
  ulong n; f.rawRead((&n)[0..1]);
  rag.index.length = 0;
  foreach (_; 0..n) {
    rag.index ~= Chunk(f.readRAG!char().idup, // chunk.origin
                       f.readRAG!char().idup, // chunk.text
                       f.readRAG!char().idup, // chunk.hash
                       f.readRAG!float());    // chunk.embedding
  }
  if (verbose) writefln("[RAG] Loaded %d chunks", rag.index.length);
  }
}


unittest {
  import utils : check;
  import std.format : format;

  void checkFloat(float result, float expected, string label) {
    import std.math : abs;
    assert(abs(result - expected) < 1e-5f, label ~ format(" got %f expected %f", result, expected));
    writefln("  PASS: %s", label);
  }

  checkFloat(cosineSimilarity([1f, 0f], [1f, 0f]),  1.0f, "cosineSimilarity: identical");
  checkFloat(cosineSimilarity([1f, 0f], [0f, 1f]),  0.0f, "cosineSimilarity: orthogonal");
  checkFloat(cosineSimilarity([1f, 0f], [-1f, 0f]), -1.0f, "cosineSimilarity: opposite");
  checkFloat(cosineSimilarity([], []), 0.0f, "cosineSimilarity: zero vectors");
}

