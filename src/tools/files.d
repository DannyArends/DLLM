/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module files;

import includes;

import std.array : join;
import std.algorithm : canFind;
import std.conv : to;
import std.path : baseName, buildNormalizedPath;
import std.process : execute;
import std.json : JSONValue;
import std.file : readText, getSize, exists, isDir, dirEntries, SpanMode, write, tempDir;
import std.format : format;
import std.stdio : writefln;
import std.string : replace, strip, toStringz, splitLines, indexOf;
import std.random : uniform;

import utils : CWD;
import model : tokenize;
import agent : Agent;
import rag : ingestReport, query;
import tools : Tool, RegisterTools;

mixin RegisterTools;

immutable string memento = "./templates/MEMENTO.md";

// A name without directories, dots or separators
string plain(string name) { return(name.baseName.replace(".", "").replace("/", "").replace("\\", "")); }

string getTempPath(ref Agent agent, string prefix, string extension = "txt") {
  string path = buildNormalizedPath(format("%s/%s_%08x.%s", CWD, prefix.plain, uniform!uint(), extension.plain));
  agent.tmp ~= path;
  return(path);
}

@Tool("Query the RAG index with a question, returns the most relevant excerpts.")
string queryRAG(ref Agent agent, string question) {
  auto results = agent.rag.query(question);
  return results.length > 0 ? results.join("\n---\n") : "No relevant results found.";
}

@Tool("Search for a pattern in files at path, returns up to max_results matching lines with file and line number")
string grepFiles(string path, string pattern, string max_results) {
  int maxLines = to!int(max_results);
  auto result = execute(["grep", "-rn", "-m", to!string(maxLines), pattern, path]);
  return result.output.strip().length > 0 ? result.output.strip() : "No matches found";
}

@Tool("Read lines from a file located at path. Reads all lines from start to end (1-based) and returns them. 
Set end to \"-1\" to read until the end of the file")
string readFile(ref Agent agent, string path, string start = "1", string end = "-1") {
  auto lines = readText(path).splitLines();
  int s = to!int(start) - 1;
  int e = to!int(end);
  if (s < 0) s = 0;
  if (e == -1 || e > cast(int)lines.length) e = cast(int)lines.length;
  if (s >= e) return("Error: start after end");
  auto ret = lines[s..e].join("\n");
  auto n = agent.tokenize(ret);
  if(n.length > (0.2 * llama_n_ctx_seq(agent.ctx))) return("Error: tokens exceed KV-window, please use a smaller range or readFileIntoRAG");
  return ret;
}

@Tool("Read / Load the contents of a file located at path into the RAG.")
string readFileIntoRAG(ref Agent agent, string path) { return(agent.rag.ingestReport("File", path, readText(path))); }

@Tool("Check if a file or directory exists. Returns 'true' or 'false'.")
string pathExists(string path) { return exists(path) ? "true" : "false"; }

@Tool("Load an image at path into the vision context. The returned [image] marker embeds the image in the tool response.")
string loadImage(ref Agent agent, string path) {
  if(agent.vision is null) return("Error: vision context not initialized");
  mtmd_bitmap* bmp = mtmd_helper_bitmap_init_from_file(agent.vision, path.toStringz(), false, mtmd_helper_init_opt_default()).bitmap;
  if(bmp is null) return(format("Error: failed to load image at '%s'", path));
  agent.bitmaps ~= bmp;
  return(format("Image loaded from '%s': <__media__>", path));
}

@Tool("Get file size in bytes. Returns an error if the file doesn't exist or is a directory.")
string fileSize(string path) {
  if (!exists(path)) return "Error: File does not exist";
  if (isDir(path)) return "Error: Path is a directory, not a file";
  return to!string(getSize(path));
}

@Tool("List files and directories in a path. Returns names, paths, type, and size")
string listDirectory(string path) {
  if (!exists(path)) return "Error: Path does not exist";
  if (!isDir(path)) return "Error: Path is not a directory";

  JSONValue[] entries;
  foreach (entry; dirEntries(path, SpanMode.shallow)) {
    JSONValue item = JSONValue.emptyObject;
    item["name"] = JSONValue(baseName(entry.name));
    item["path"] = JSONValue(buildNormalizedPath(entry.name));
    item["type"] = JSONValue(entry.isDir ? "dir" : "file");
    item["size"] = entry.isDir ? JSONValue("-") : JSONValue(entry.size);
    entries ~= item;
  }
  return JSONValue(entries).toString();
}

@Tool("Write content to a file in the ./workspace/ folder. Returns a path to the file.")
string writeFile(ref Agent agent, string content, string extension = "txt") {
  string path = getTempPath(agent, "agent", extension);
  path.write(content);
  return path;
}

@Tool("Write a Memento to your future self, returns nothing")
string writeMemento(ref Agent agent, string content) {
  if (agent.id != 0) return("Error: only the master agent writes the memento");
  memento.write(content);
  writefln("=== Wrote to '%s'", memento);
  return JSONValue.emptyObject.toString();
}

@Tool("Plays a 16-bit PCM WAV file at path on the host speakers.")
string playWAV(string path) {
  if (!exists(path)) return "Error: file does not exist";
  if (path.canFind("'", ";", "&", "|", "`")) return "Error: invalid characters in path";
  version(Windows) { auto r = execute(["powershell", "-c", "(New-Object Media.SoundPlayer '" ~ path ~ "').PlaySync()"]); }
  version(linux) { auto r = execute(["aplay", path]); }
  return r.status == 0 ? "OK" : "Error: " ~ r.output.strip();
}
