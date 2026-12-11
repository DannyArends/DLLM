/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module chat;

import std.algorithm : endsWith;

enum string TOOL_OPEN = "<tool_call>";    /// Starts a tool call in the response of the model
enum string TOOL_CLOSE = "</tool_call>";  /// Ends a tool call
enum string IM_START = "<|im_start|>";    /// Starts a chat turn, generation stops when the model writes it
enum string IM_END = "<|im_end|>";        /// Ends a chat turn
enum string THINK_END = "</think>\n";     /// Ends the thinking of the model

// Follows generated text for tool calls, a tag can arrive in pieces so the tail of the text is kept
struct ToolCalls {
  string tail;                    /// Tail of the generated text, as long as the longest tag
  bool inside = false;            /// Currently inside a tool call

  // Add generated text, true when a tool call just ended
  bool feed(string piece) {
    tail ~= piece;
    if(tail.length > TOOL_CLOSE.length) tail = tail[$ - TOOL_CLOSE.length .. $];
    if(!inside && tail.endsWith(TOOL_OPEN)) { inside = true; tail = ""; }
    if(inside && tail.endsWith(TOOL_CLOSE)) { inside = false; tail = ""; return(true); }
    return(false);
  }
}

unittest {
  ToolCalls calls;
  assert(!calls.feed("text <tool") && !calls.inside);
  assert(!calls.feed("_call>") && calls.inside);
  assert(!calls.feed("{\"name\": \"x\"}") && calls.inside);
  assert(calls.feed("</tool_") == false);
  assert(calls.feed("call>") && !calls.inside);
}
