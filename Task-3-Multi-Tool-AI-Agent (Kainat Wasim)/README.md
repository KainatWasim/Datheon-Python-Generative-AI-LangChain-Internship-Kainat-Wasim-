# Multi-Tool Autonomous AI Agent

**Datheon Python + Generative AI & LangChain Internship - Task 3**
**Designed by Kainat Wasim**

## Overview
A Python console application in which a LangChain agent, powered by Google
Gemini, chooses its own tools, runs them, reads the results and repeats
until it can answer. No tool choice is hardcoded.

## Features
- Autonomous, multi-step tool calling
- Execution trace: tool, action, status, observation and final answer
- Safe calculator and sandboxed file reader
- Friendly errors; the session survives failures
- Each question is handled independently (no conversation memory)

## Technology Stack
Python 3.10+, LangChain 1.x (`create_agent`, the successor to
`AgentExecutor`), langchain-google-genai, DuckDuckGo via `ddgs`,
python-dotenv, pytest.

## Tools
| Tool | What it does |
|------|--------------|
| `web_search` | Returns up to 5 titles, descriptions and URLs |
| `calculator` | `+ - * / ** ^ ( )` using an AST whitelist, never `eval()` |
| `file_reader` | Reads UTF-8 `.txt` files in `data/` (max 100 KB) |

## Project Structure
```
AI-Autonomous-Agent/
  main.py            CLI
  agent.py           Agent loop and trace events
  config.py          Settings from .env
  tools/             web_search.py, calculator.py, file_reader.py
  data/sample.txt
  tests/test_agent.py
  conftest.py        Lets pytest import the project
  screenshots/       Put your run screenshots here
  requirements.txt, .env.example, .gitignore, README.md
```

## Installation (Windows 10)
1. Install Python 3.10 or newer from python.org and tick
   **Add Python to PATH**.
2. Open Command Prompt in the project folder.
3. Create and activate a virtual environment:
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```bat
   pip install -r requirements.txt
   ```

## Gemini API Configuration
1. Create a key at https://aistudio.google.com/apikey
2. Copy the example file and edit it:
   ```bat
   copy .env.example .env
   notepad .env
   ```
3. Set `GEMINI_API_KEY`. `GEMINI_MODEL` is optional (default
   `gemini-3.5-flash-lite`). Quotas and pricing depend on your account.

## Run
```bat
python main.py
```
Type `exit` to quit.

## Usage and Testing Examples
| Test | Prompt | Expected behaviour |
|------|--------|--------------------|
| Search | Search for the latest developments in artificial intelligence | `web_search`, answer with URLs |
| Calculator | Calculate (250 * 4) + 150 | `calculator`, 1150 |
| File | Read and summarize data/sample.txt | `file_reader`, summary |
| Multi-tool | Search Pakistan's population and approximate area, then calculate population density | `web_search`, then `calculator` |

Live answers and the order of tool calls are decided by the model and may vary.

Offline tests (no key or internet needed):
```bat
python -m pytest -q
```
These cover the tools and the agent loop with a scripted model. They do not
test Gemini or live search; use the four prompts above for that.

## Error Handling
Invalid keys, quota limits, unknown models, timeouts and network failures
show short messages. Tool errors are returned to the agent so it can retry or
explain. A step limit stops endless loops.

## Security
- The key is read from `.env`, which is in `.gitignore`. Never commit it.
- Error messages do not print the raw exception or the key.
- File access is limited to `.txt` files inside `data/`.
- The agent is told to treat tool output as data, which reduces but does not
  eliminate prompt-injection risk.
- Text read from files and search queries are sent to external services, so
  do not put private data in `data/`.

## Troubleshooting
- **Search failed:** DuckDuckGo can rate-limit; wait a minute and retry.
- **Model not found:** set a current model name in `GEMINI_MODEL`.

## Author
**Designed by Kainat Wasim**
