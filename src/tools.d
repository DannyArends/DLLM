/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module tools;

import std.algorithm : canFind, filter, map;
import std.array : appender, array, join;
import std.format : format;
import std.json : JSONValue, parseJSON;
import std.regex : regex, matchAll;
import std.stdio : writefln;

import includes;
import chat : TOOL_CLOSE, TOOL_OPEN;
import agent : Agent, GEN_BUDGET;
import model : fit;

// UDA for marking tool functions
struct Tool {
  string description;
  string access = "r";            /// Access to a path argument of the tool: "r" project root, "w" workspace only
}

// Tool parameter definition
struct ToolParam {
  string name;
  string type;
}

// Tool definition
struct ToolDef {
  string name;
  string description;
  ToolParam[] parameters;
  string function(ref Agent, JSONValue) executor;
}

// Tool Call definition
struct ToolCall {
  string name;
  JSONValue arguments;
}

// Tool registry
__gshared ToolDef[] ALL_TOOLS;

// Mixin template to auto-register all @Tool functions in a module
mixin template RegisterTools() {
  static this() {
    import tools : ALL_TOOLS, Tool, ToolDef, ToolParam;
    import std.conv : to;
    import std.format : format;
    import std.traits : hasUDA, getUDAs, ParameterIdentifierTuple, Parameters;
    import std.json : JSONValue, JSONType;
    import std.array : join;

    import agent : Agent;
    import utils : requirePath;

    // Get reference to current module an scan all functions for UDAs
    mixin("alias ThisModule = " ~ __MODULE__ ~ ";");

    static foreach(name; __traits(allMembers, ThisModule)) {{
      static if (name != "object" && name != "ThisModule") {
        mixin("alias member = " ~ name ~ ";");
        static if (is(typeof(member) == function)) {
          static if (hasUDA!(member, Tool)) {
            // Get the tool description, parameters, and executor
            enum description = getUDAs!(member, Tool)[0].description;
            enum access = getUDAs!(member, Tool)[0].access;
            alias ParamNames = ParameterIdentifierTuple!member;

            enum takesAgent = ParamNames.length > 0 && is(Parameters!member[0] == Agent);
            static if (takesAgent) alias ToolNames = ParamNames[1 .. $]; else alias ToolNames = ParamNames;

            ToolParam[] parameters;
            static foreach(paramName; ToolNames) { parameters ~= ToolParam(paramName, "string"); }

            // Build the tool executor
            auto executor = (ref Agent agent, JSONValue args) {
              static foreach(paramName; ToolNames) {
                if (paramName !in args) { return(format("Error: Missing parameter '%s'",paramName)); }
              }

              string[] argValues;
              static foreach(paramName; ToolNames) {
                argValues ~= args[paramName].type == JSONType.string ? args[paramName].str : args[paramName].toString(); 
              }
              static foreach(i, paramName; ToolNames) {
                static if (paramName == "path") requirePath(argValues[i], access);  // Every path argument is checked here
              }
              enum callStr = {
                  string[] argRefs = takesAgent ? ["agent"] : [];
                  static foreach(i; 0 .. ToolNames.length) { argRefs ~= "argValues[" ~ i.to!string ~ "]"; }
                  return "return member(" ~ argRefs.join(", ") ~ ");";
              }();
              mixin(callStr);
            };
            ALL_TOOLS ~= ToolDef(name, description, parameters, executor);
          }
        }
      }
    }}
  }
}

// Parse tool call from model output
ToolCall[] parse(string response) {
  ToolCall[] calls;
  auto pattern = regex(format(r"%s\s*(\{.*?\})\s*%s", TOOL_OPEN, TOOL_CLOSE), "gs");
  foreach(match; matchAll(response, pattern)) {
    try {
      JSONValue json = parseJSON(match[1].map!(c => c < 0x20 ? ' ' : c).array);
      if ("name" in json && "arguments" in json) { calls ~= ToolCall(json["name"].str, json["arguments"]); }
    } catch (Exception e) {
      writefln("Failed to parse tool call: %s", e.msg);
    }
  }
  return(calls);
}

string buildJsonGrammar() {
  auto names = ALL_TOOLS.map!(t => "\"\\\"" ~ t.name ~ "\\\"\"").join(" | ");
  return(`
root ::= "{" ws "\"name\"" ws ":" ws toolname ws "," ws "\"arguments\"" ws ":" ws object ws "}` ~ TOOL_CLOSE ~ `"
toolname ::= ` ~ names ~ `
object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"
array ::= "[" ws (value (ws "," ws value)*)? ws "]"
value ::= string | number | object | array | "true" | "false" | "null"
string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number ::= "-"? ([0-9] | [1-9] [0-9]+) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
ws ::= [ \t\n\r]*
`);
}

// Execute tool by name with JSON arguments
string executeTool(ref Agent agent, string toolName, JSONValue args) {
  try {
    foreach(tool; ALL_TOOLS) {
      if (tool.name == toolName) return(tool.executor(agent, args));
    }
    return("Error: unknown tool '" ~ toolName ~ "'");
  } catch (Exception e) { return(format("Error: %s", e.msg)); }
}

// Execute all tool calls and format responses
string execute(ref Agent agent, const ToolCall[] calls) {
  size_t used = agent.kvPos + GEN_BUDGET;
  size_t room = llama_n_ctx_seq(agent.ctx) > used ? llama_n_ctx_seq(agent.ctx) - used : 0;  // Tokens left for the results
  return(calls.map!((call) {
    return(JSONValue(["tool": JSONValue(call.name), 
                      "result": JSONValue(agent.fit(executeTool(agent, call.name, call.arguments), room / calls.length))]).toString());
  }).join);
}

// Generate tools JSON for system prompt
string toolsToJSON(const(string)[] exclude = []) {
  auto result = appender!string;

  result ~= "[";
  foreach(i, tool; ALL_TOOLS.filter!(t => !exclude.canFind(t.name)).array) {
    if (i > 0) result ~= ",";

    JSONValue properties = JSONValue.emptyObject;
    foreach(param; tool.parameters) { properties[param.name] = JSONValue(["type": JSONValue(param.type)]); }

    JSONValue toolJson = JSONValue([
      "name": JSONValue(tool.name),
      "description": JSONValue(tool.description),
      "parameters": JSONValue(["type": JSONValue("object"),"properties": properties])
    ]);
    result ~= toolJson.toString();
  }
  result ~= "]";
  return(result.data);
}
