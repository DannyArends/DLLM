/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module agents;

import includes;
import utils;

import std.conv : text;
import std.json : JSONType, JSONValue, parseJSON;
import std.parallelism : task;
import std.range : take, zip;

import agent : Agent, clear;
import loop : turn;
import model : freeSamplers, view;
import swarm : Swarm;
import tools : Tool, RegisterTools;

mixin RegisterTools;

// Run a task on a sub-agent in a sequence of its own, returns its final answer
string runChild(Swarm swarm, size_t id, string description) {
  auto seq = swarm.acquire();  // Waits while all sequences are in use
  Agent child = swarm.proto;
  child.model = swarm.proto.model.view(swarm.grammar);
  child.id = id; child.seq = seq; child.verbose = false;
  child.history = [llama_chat_message(toStringz("system"), toStringz(swarm.system)),
                   llama_chat_message(toStringz("user"), toStringz(description))];
  scope(exit) {
    child.clear();  // The sequence must be empty before another agent takes it
    child.model.freeSamplers();
    utils.free(child);
    swarm.release(seq);
  }
  writefln("[a%d] start: %s", id, description.take(60).text);
  string answer = child.turn();
  writefln("[a%d] done", id);
  return(answer.length > 0 ? answer : "No answer, the sub-agent failed");
}

// The tasks in a tool argument: a JSON array of strings, or a single task
string[] parseTasks(string tasks) {
  try {
    auto json = parseJSON(tasks);
    if (json.type == JSONType.array) return(json.array.map!(t => t.type == JSONType.string ? t.str : t.toString).array);
  } catch (Exception e) { }  // Not JSON, a single task
  return([tasks]);
}

@Tool("Run sub-agents in parallel and return their final answers. tasks is a JSON array of task descriptions, a single task is also accepted. A sub-agent has the same tools but knows nothing of this conversation, so every task must be self-contained and name the files it needs. Use it for independent tasks.")
string spawnAgent(ref Agent agent, string tasks) {
  if (agent.id != 0) return("Error: sub-agents cannot spawn agents");
  auto list = parseTasks(tasks);
  auto jobs = list.map!(t => task!runChild(agent.swarm, agent.swarm.newId(), t)).array;
  foreach (job; jobs) job.executeInNewThread();
  return(JSONValue(zip(list, jobs).map!(p => JSONValue(["task": JSONValue(p[0]), "answer": JSONValue(p[1].yieldForce)])).array).toString());
}
