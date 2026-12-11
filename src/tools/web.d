/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module web;

import std.array : appender, split;
import std.conv : to;
import std.json : JSONValue, parseJSON;
import std.format : format;
import std.file : exists;
import std.path : baseName, buildPath, extension;
import std.net.curl : download, get, HTTP;
import std.regex : regex, replaceAll;
import std.stdio : writefln;
import std.string : strip, fromStringz;
import std.uri : encodeComponent;

import agent : agent;
import files : getTempPath;
import rag : ingest;
import tools : Tool, RegisterTools;
import model : tokenize;
import utils : CWD;

mixin RegisterTools;

string ingestFmt = "Web '%s' (%d characters, %d tokens), ingested as %d chunks into RAG";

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
    int maxResults = to!int(max_results);
    string url = "http://localhost:8080/search?q=" ~ encodeComponent(query) ~ "&format=json";
    
    // Fetch search results (already limited by API)
    auto http = HTTP();
    http.addRequestHeader("User-Agent", "Lynx (textmode)");
    auto response = get(url, http);
    auto json = parseJSON(cast(string)response);
    JSONValue[] results;

    if ("results" in json) {
      foreach(i, item; json["results"].array) {
        if (i >= maxResults) break;
        JSONValue result = JSONValue.emptyObject;
        result["title"] = "title" in item ? item["title"] : JSONValue("No title");
        result["url"] = "url" in item ? item["url"] : JSONValue("");
        //result["content"] = "content" in item ? item["content"] : JSONValue("");
        //result["category"] = "category" in item ? item["category"] : JSONValue("");
        //result["score"] = "score" in item ? item["score"] : JSONValue(0);
        results ~= result;
      }
    }

    return(results.length > 0 ? JSONValue(results).toString() : "No results found");
  } catch (Exception e) { return(format("Error: %s", e.msg)); }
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

