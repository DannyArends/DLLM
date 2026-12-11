/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module sandbox;

version(Posix) import core.sys.posix.unistd : getgid, getuid;

import std.file : isDir, write, exists;
import std.format : format;
import std.json : JSONValue;
import std.process : execute;
import std.stdio : writeln;
import std.string : strip, toLower, indexOf;

import files : getTempPath;
import tools : Tool, RegisterTools;
import utils : isSafePath, CWD;

mixin RegisterTools;

@Tool("Execute code located at path in an isolated Docker sandbox, make sure path is an absolute path. Supported languages: 
Python, Javascript, Bash, D, and R.")
string runCode(string language, string path) {
  if (!isSafePath(path, "w")) return(format("Error: path outside allowed directory: '%s'", CWD));
  if (!exists(path)) return(format("Error: file '%s' does not exist", path));
  if (isDir(path)) return(format("Error: path '%s' is a directory, not a file", path));
  try {
    string image;
    string lang_cmd;
    switch (language.toLower()) {
      case "python":     image = "dllm-python";   lang_cmd = "python3 /code"; break;
      case "javascript": image = "node:alpine";   lang_cmd = "node /code";    break;
      case "bash":       image = "alpine";        lang_cmd = "sh /code";      break;
      case "r":          image = "r-base";        lang_cmd = "Rscript /code"; break;
      case "d":          image = "dlanguage/dmd"; lang_cmd = "dmd -run /code"; break;
      default: return(format("Error: unsupported language '%s'", language));
    }

    string[] args = ["docker", "run", "--rm",
      "--network", "none",
      "--memory", "1024m",
      "--memory-swap", "1024m",
      "--cpus", "2.0",
      "--pids-limit", "256",
      "--ulimit", "nofile=1024:1024",
      "--ulimit", "fsize=268435456",
      "--cap-drop", "ALL",
      "--security-opt", "no-new-privileges",
      "--read-only",
      "--tmpfs", "/tmp:rw,nosuid,size=256m",
      "-e", "HOME=/tmp",
      "-e", "MPLCONFIGDIR=/tmp",
      "-v", path ~ ":/code:ro",
      "-v", CWD ~ ":/workspace"];
    version(Posix) args ~= ["--user", format("%d:%d", getuid(), getgid())];
    if (exists(CWD ~ "RAG.bin")) args ~= ["--mount", format("type=bind,source=%sRAG.bin,target=/workspace/RAG.bin,readonly", CWD)];
    auto result = execute(args ~ [image,
      "sh", "-c", "cd /workspace && timeout -s KILL 60 " ~ lang_cmd  // lang_cmd = just the interpreter + /code
    ]);
    auto json = JSONValue(["exit_code": JSONValue(result.status), "output": JSONValue(result.output.strip())]);
    if (result.status != 0) {
      json["hint"] = "runCode has no network access, use downloadFile(url, filename) to get online data into the workspace";
    }
    return(json.toString());
  } catch (Exception e) { return(format("Error: %s", e.msg)); }
}

// Build a Python image which has standard python stuff inside it
// If we need to update, run: docker rmi dllm-python
void ensurePythonImage(string tag = "dllm-python") {
  // Check if image exists
  auto check = execute(["docker", "images", "-q", tag]);
  if (check.output.strip().length > 0) return;

  // Build from inline Dockerfile
  writeln("[docker] Building Python sandbox image...");
  string dockerfile = "FROM python:3.12-slim\n
                       RUN apt-get update && apt-get install -y lame ffmpeg && rm -rf /var/lib/apt/lists/*\n
                       RUN pip install --no-cache-dir numpy scipy pandas matplotlib scikit-learn gtts pydub\n";
  auto tmp = getTempPath("Dockerfile", "dock");  // no extension
  tmp.write(dockerfile);
  auto result = execute(["docker", "build", "-t", tag, "-f", tmp, "."]);
  if (result.status != 0) writeln("[docker] Build failed: ", result.output);
}

