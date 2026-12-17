/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module utils;

import includes;

public import core.stdc.stdlib : exit;
public import core.stdc.stdio : fflush;
public import std.algorithm : any, canFind, count, endsWith, map, min, sort, sum;
public import std.array : appender, array, replace, join, split;
public import std.digest.md : md5Of, toHexString;
public import std.encoding : sanitize;
public import std.format : format;
public import std.file : getcwd, exists, readText, remove, mkdirRecurse;
public import std.json : JSONValue, parseJSON;
public import std.math : sqrt, exp;
public import std.numeric : dotProduct;
public import std.path : baseName, buildNormalizedPath, absolutePath, isAbsolute, dirSeparator, dirName;
public import std.parallelism : totalCPUs;
public import std.random : uniform;
public import std.range : chunks, take, zip;
public import std.regex : regex, matchAll;
public import std.stdio : File, readln, write, writeln, writef, writefln;
public import std.string : strip, fromStringz, toStringz, lastIndexOf, startsWith;
public import core.time : MonoTime;
public import std.typecons : tuple;

static if(!__traits(compiles, LLAMA_TOKEN_NULL)) {
    llama_token LLAMA_TOKEN_NULL = -1;
}

extern(Windows) uint SetConsoleOutputCP(uint wCodePageID);

immutable string CRD;
immutable string CWD;

shared static this() {
  CRD = buildNormalizedPath(getcwd());
  CWD = buildNormalizedPath(CRD ~ dirSeparator ~ "workspace") ~ dirSeparator;
}

// True if path lies inside the project root ("r") or the workspace (otherwise), compared on a directory boundary
bool isSafePath(string path, string f) {
  return((buildNormalizedPath(path.absolutePath()) ~ dirSeparator).startsWith((f == "r") ? CRD ~ dirSeparator : CWD));
}

// Resolve a path given by the model in place, false when it is outside the allowed directories.
// A relative path is the project root's when that exists or can be written, otherwise the workspace's
bool resolve(ref string path, string f) {
  string inSandbox = dirSeparator ~ CWD.baseName ~ dirSeparator;  // How the scripts in the sandbox see the workspace
  if(buildNormalizedPath(path).startsWith(inSandbox)) path = buildNormalizedPath(CWD, buildNormalizedPath(path)[inSandbox.length .. $]);
  if(!path.isAbsolute) {
    string inRoot = buildNormalizedPath(CRD, path);
    path = (inRoot.exists || (f == "w" && isSafePath(inRoot, f))) ? inRoot : buildNormalizedPath(CWD, path);
  }
  return(isSafePath(path, f));
}

void free(T)(T agent) { foreach(file; agent.tmp) { if(file.exists()){ file.remove(); } } }

// No ouput, only warnings from llama layer
extern(C) void silent_log(ggml_log_level level, const char* text, void* user_data) {
  if(level == GGML_LOG_LEVEL_ERROR || fromStringz(text).canFind("buffer size")){ writef("%s", fromStringz(text)); }
}

// Setup console so windows can 'handle emoji'
void setupConsole() {
  version(Windows) { SetConsoleOutputCP(65001); }
  llama_log_set(&silent_log, null);
  mtmd_helper_log_set(&silent_log, null);
}

// Check if not null, if it is exit()
T check(T)(T ptr, string msg) { if (!ptr) { writefln("[ERROR] %s", msg); exit(1); } return ptr; }

void check(string result, string expected, string label) {
  if (result == expected) {
    writefln("  PASS: %s", label);
  } else { writefln("  FAIL: %s — got '%s', expected '%s'", label, result, expected); assert(false); }
}

// nTokens across all chunks
int nTokens(mtmd_input_chunks* chunks) {
  int total = 0;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
    total += mtmd_input_chunk_get_n_pos(mtmd_input_chunks_get(chunks, i));
  }
  return total;
}

// Write an array as binary
void writeRAG(T)(ref File f, T[] data) {
  ulong len = data.length; f.rawWrite((&len)[0..1]); f.rawWrite(data);
}

// Read an array from binary
T[] readRAG(T)(ref File f) {
  ulong len; f.rawRead((&len)[0..1]);
  if (len > 100_000_000){ throw new Exception(format("Corrupt RAG: implausible length %d", len)); }
  T[] buf = new T[len]; f.rawRead(buf); return buf;
}

unittest {
  // Read permission: must be within CRD (project root)
  check(isSafePath(CRD, "r") ? "true" : "false", "true", "isSafePath: CRD root allowed for read");
  check(isSafePath(CRD ~ "/src", "r") ? "true" : "false", "true", "isSafePath: subdir allowed for read");
  check(isSafePath(CRD ~ "/src/main.d", "r") ? "true" : "false", "true", "isSafePath: file allowed for read");
  check(isSafePath("/etc/passwd", "r") ? "true" : "false", "false", "isSafePath: /etc/passwd blocked for read");
  check(isSafePath("/tmp/evil", "r") ? "true" : "false", "false", "isSafePath: /tmp blocked for read");

  // Write permission: must be within CWD (workspace only)
  check(isSafePath(CWD ~ "file.txt", "w") ? "true" : "false", "true",  "isSafePath: workspace file allowed for write");
  check(isSafePath(CRD ~ "/src", "w") ? "true" : "false", "false", "isSafePath: src blocked for write");
  check(isSafePath("/etc/passwd", "w") ? "true" : "false", "false", "isSafePath: /etc/passwd blocked for write");
  check(isSafePath(CRD ~ "-evil/file.txt", "r") ? "true" : "false", "false", "isSafePath: sibling sharing root prefix blocked for read");

  // Path traversal attempts
  check(isSafePath(CWD ~ "../src", "w") ? "true" : "false", "false", "isSafePath: traversal blocked for write");
  check(isSafePath(CWD ~ "../src", "r") ? "true" : "false", "true",  "isSafePath: traversal within CRD allowed for read");

  // Relative paths: a bare name written goes to the workspace, an existing project file is read from the root
  string p = "x.py";
  check(p.resolve("w") ? p : "", CWD ~ "x.py", "resolve: bare name for write is the workspace's");
  p = "workspace/x.py";
  check(p.resolve("w") ? p : "", CWD ~ "x.py", "resolve: workspace prefix for write is not doubled");
  p = "src/main.d";
  check(p.resolve("r") ? p : "", buildNormalizedPath(CRD, "src/main.d"), "resolve: project file for read");
  p = "src/main.d";
  check(p.resolve("w") ? "yes" : "no", "no", "resolve: an existing project file is not writable");
  p = "../outside.txt";
  check(p.resolve("w") ? p : "", "", "resolve: traversal blocked for write");
}

