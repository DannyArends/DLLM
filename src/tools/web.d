/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module web;

import std.algorithm : map;
import std.array : appender, array, split;
import std.conv : to;
import std.process : environment;
import std.format : format;
import std.file : exists;
import std.json : JSONValue, parseJSON;
import std.path : baseName, buildPath, extension;
import std.net.curl : download, get, HTTP, post;
import std.regex : regex, replaceAll;
import std.stdio : writefln;
import std.string : strip, fromStringz;

import agent : agent;
import files : getTempPath;
import rag : ingest;
import tools : Tool, RegisterTools;
import model : tokenize;
import utils : CWD;

mixin RegisterTools;

enum string ingestFmt = "Web '%s' (%d characters, %d tokens), ingested as %d chunks into RAG";
enum string searchErrFmt = "Error: web search failed, HTTP %d (429 rate limit, 401/403 bad key or blocked IP). Do not retry, tell the user.";

@Tool("Read the text of a web page into memory (RAG), no file is created. To get data for a script, use downloadFile instead.")
string webFetch(string url) {
  try {
    //writefln("=== Fetching: %s", url);
    auto http = HTTP(url);
    http.addRequestHeader("User-Agent", "Lynx (textmode)");

    auto contentBuffer = appender!(ubyte[]);
    http.onReceive = (ubyte[] data) { contentBuffer ~= data; return data.length; };
    http.perform();
    string content = cast(string)contentBuffer.data;

    // Remove entire <head> section
    content = replaceAll(content, regex(r"<head[^>]*>.*?</head>", "gis"), "");

    // Remove scripts, styles, and comments
    content = replaceAll(content, regex(r"<script[^>]*>.*?</script>", "gis"), "");
    content = replaceAll(content, regex(r"<style[^>]*>.*?</style>", "gis"), "");
    content = replaceAll(content, regex(r"<!--.*?-->", "gs"), "");

    // Strip remaining HTML tags
    content = replaceAll(content, regex(r"<[^>]+>"), " ");

    // Collapse whitespace
    content = replaceAll(content, regex(r"\s+"), " ");
    content = content.strip();
    auto nChunk = agent.rag.ingest(content, url);
    return(ingestFmt.format(url, content.length, nChunk[0], nChunk[1]));
  } catch (Exception e) { return "Error: " ~ fromStringz(e.msg); }
}

@Tool("Search the web using a query")
string webSearch(string query, string max_results) {
  try {
    auto key = environment.get("KEENABLE_API_KEY");
    auto http = HTTP(key.length > 0 ? "https://api.keenable.ai/v1/search" : "https://api.keenable.ai/v1/search/public");
    if (key.length > 0) http.addRequestHeader("X-API-Key", key); else http.addRequestHeader("X-Keenable-Title", "DLLM");
    auto body = appender!string;
    http.method = HTTP.Method.post;
    http.setPostData(JSONValue(["query": JSONValue(query), "max_results": JSONValue(to!int(max_results))]).toString(), "application/json");
    http.onReceive = (ubyte[] data) { body ~= cast(string)data; return data.length; };
    http.perform();
    if (http.statusLine.code != 200) {
      writefln("[webSearch] HTTP %d: %s", http.statusLine.code, body.data);  // For the human, the model only gets the fixed message
      return(format(searchErrFmt, http.statusLine.code));
    }
    auto results = parseJSON(body.data)["results"].array.map!(item => JSONValue(["title": item["title"], "url": item["url"]])).array;
    return(results.length > 0 ? JSONValue(results).toString() : "No results found");
  } catch (Exception e) { return(format("Error: web search failed (%s). Do not retry, use webFetch or downloadFile with a known URL.", e.msg)); }
}

@Tool("Download an image from a URL to a local temporary file, returns the local file path")
string downloadImage(string url) {
  try {
    auto clean = url.split("?")[0].split("#")[0];  // strip query string and fragment
    string ext = clean.extension;
    if (ext.length == 0 || ext.length > 5) ext = ".png";
    string path = getTempPath("image", ext[1..$]);
    download(url, path);
    return(path);
  } catch (Exception e) { return("Error downloading image: " ~ e.msg); }
}

@Tool("Download a file from a URL into the workspace under the given file name, returns the local file path. runCode has no network access and runs inside the workspace directory, so open the file there by its file name only.")
string downloadFile(string url, string filename) {
  try {
    string path = buildPath(CWD, filename.baseName);
    if (path.exists) return(format("Error: file '%s' already exists", path));
    download(url, path);
    return(path);
  } catch (Exception e) { return("Error downloading file: " ~ e.msg); }
}

