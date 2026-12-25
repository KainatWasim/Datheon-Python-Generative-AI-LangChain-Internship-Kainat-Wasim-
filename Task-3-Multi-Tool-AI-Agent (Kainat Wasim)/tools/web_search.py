"""Web search tool powered by DuckDuckGo (ddgs package)."""

from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool

MAX_RESULTS = 5


@tool
def web_search(query: str) -> str:
    """Search the web for current or factual information.

    Returns result titles, descriptions and source URLs.
    """
    query = query.strip()
    if not query:
        return "Error: the search query is empty."
    try:
        results = DDGS(timeout=15).text(query, max_results=MAX_RESULTS)
    except DDGSException as exc:
        return f"Error: search failed ({type(exc).__name__}). Try again."
    except Exception as exc:  # network errors must not crash the agent
        return f"Error: search unavailable ({type(exc).__name__})."
    if not results:
        return "Error: no search results found."
    return "\n\n".join(
        f"{number}. {item.get('title', 'Untitled')}\n"
        f"   {item.get('body', 'No description')}\n"
        f"   URL: {item.get('href', 'N/A')}"
        for number, item in enumerate(results, start=1)
    )
