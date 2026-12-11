/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module loop;

import includes;
import utils;

import agent : Agent, clean, clear, condense, generate, prompt;
import tools : execute, parse;

/** Run the tool calling loop of an agent until it answers without a tool call, returns that answer. The master streams its output, sub-agents only report events */
string turn(ref Agent agent) {
  string answer;
  do {
    if (agent.kvMsgs == 0) agent.clear();  // Nothing reusable in the KV cache, start from scratch
    llama_token[] tokens;
    if (!agent.generate(tokens, agent.prompt(true, agent.kvMsgs), agent.id == 0)) { writefln("[ERROR] agent %d: prompt evaluation failed", agent.id); break; }
    answer = agent.clean(tokens);
    auto calls = answer.parse();
    if (agent.id != 0) foreach (call; calls) writefln("[a%d] %s", agent.id, call.name);
    auto te = MonoTime.currTime;
    auto results = agent.execute(calls);
    if (agent.id == 0) writefln("tools: %d ms", (MonoTime.currTime - te).total!"msecs");
    if (results.length == 0) break;
    agent.history ~= llama_chat_message(toStringz("tool"), toStringz(results));
    agent.condense();
  } while(true);
  return(answer);
}
