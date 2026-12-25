"""Console interface for the Multi-Tool Autonomous AI Agent."""

import sys

from agent import Agent, Event, build_model
from config import ConfigError, load_settings

LINE = "=" * 64
EXIT_COMMANDS = {"exit", "quit", "q"}
MAX_QUERY_LENGTH = 2000
PREVIEW_LENGTH = 600


def show_welcome(model: str) -> None:
    """Print the title screen and tool list."""
    print(f"""{LINE}
          MULTI-TOOL AUTONOMOUS AI AGENT
   Datheon Python + Generative AI & LangChain - Task 3
              Designed by Kainat Wasim
{LINE}
Model: {model}
Available tools:
  1. web_search   - search the internet (DuckDuckGo)
  2. calculator   - safe arithmetic
  3. file_reader  - read .txt files from the data folder
Type your question, or 'exit' to quit.""")


def show_event(event: Event) -> None:
    """Print one step of the execution trace."""
    if event.kind == "action":
        print(f"\n[TOOL]        {event.tool}")
        print(f"[ACTION]      {event.text}")
        print("[STATUS]      Requested")
    elif event.kind == "observation":
        preview = event.text[:PREVIEW_LENGTH]
        if len(event.text) > PREVIEW_LENGTH:
            preview += " ..."
        status = "Success" if event.ok else "Failed"
        print(f"\n[RESULT]      {event.tool}: {status}")
        print(f"[OBSERVATION] {preview}")
    else:
        print(f"\n{LINE}\nFINAL ANSWER\n{LINE}\n{event.text}\n{LINE}")


def friendly_error(error: Exception) -> str:
    """Translate an exception into a safe message without secrets."""
    details = f"{type(error).__name__} {error}".lower()
    cases = [
        (("api key", "api_key", "401", "403", "permission_denied",
          "unauthenticated"),
         "Gemini rejected the API key. Check GEMINI_API_KEY in .env."),
        (("429", "resource_exhausted", "quota"),
         "Gemini rate limit or quota reached. Wait and try again."),
        (("404", "not_found"),
         "Model not found. Check GEMINI_MODEL in .env."),
        (("timeout", "timed out", "deadline"),
         "The request timed out. Please try again."),
        (("connect", "network", "getaddrinfo", "name resolution"),
         "Network error. Check your internet connection."),
        (("500", "503", "unavailable"),
         "Gemini is temporarily unavailable. Try again shortly."),
    ]
    for keywords, message in cases:
        if any(keyword in details for keyword in keywords):
            return message
    return f"The request failed ({type(error).__name__}). Please try again."


def main() -> int:
    """Run the interactive session."""
    # Stops unusual characters from crashing older Windows consoles.
    sys.stdout.reconfigure(errors="replace")
    try:
        settings = load_settings()
        agent = Agent(build_model(settings), settings.max_steps)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1
    except Exception as exc:
        print(f"Startup error: {friendly_error(exc)}")
        return 1

    show_welcome(settings.model)
    while True:
        try:
            query = input("\nYou > ").strip()
            if not query:
                print("Please type a question.")
                continue
            if query.lower() in EXIT_COMMANDS:
                break
            if len(query) > MAX_QUERY_LENGTH:
                print(f"Keep questions under {MAX_QUERY_LENGTH} characters.")
                continue
            for event in agent.run(query):
                show_event(event)
        except EOFError:
            break
        except KeyboardInterrupt:
            print("\nInterrupted. Type 'exit' to quit.")
        except Exception as exc:  # keep the session alive
            print(f"\nError: {friendly_error(exc)}")
    print("Goodbye!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
