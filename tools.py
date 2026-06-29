"""
Tools for the Bedrock agent — 6 tools with @tool decorator.
"""
import re, json, datetime, requests
from langchain_core.tools import tool

TOOL_META = {
    "web_search":        {"emoji": "🔍", "label": "Web Search"},
    "wikipedia_search":  {"emoji": "📖", "label": "Wikipedia"},
    "arxiv_search":      {"emoji": "📄", "label": "arXiv"},
    "fetch_url":         {"emoji": "🌐", "label": "Fetch URL"},
    "calculate":         {"emoji": "🧮", "label": "Calculate"},
    "get_current_date":  {"emoji": "📅", "label": "Date/Time"},
}


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current information. Use for recent news, facts, people, prices."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        lines = []
        for r in results:
            lines.append(f"**{r.get('title', '')}**\n{r.get('body', '')}\nSource: {r.get('href', '')}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"Search error: {e}"


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for encyclopedic information about a topic."""
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(query)}"
        r = requests.get(url, timeout=8, headers={"User-Agent": "bedrock-agent/1.0"})
        if r.status_code == 200:
            data = r.json()
            title   = data.get("title", "")
            extract = data.get("extract", "No content found.")
            return f"**{title}**\n\n{extract}"
        return f"Wikipedia page not found for: {query}"
    except Exception as e:
        return f"Wikipedia error: {e}"


@tool
def arxiv_search(query: str, max_results: int = 4) -> str:
    """Search arXiv for academic papers. Use for AI/ML/science research topics."""
    try:
        url = (f"https://export.arxiv.org/search/?query={requests.utils.quote(query)}"
               f"&searchtype=all&max_results={max_results}")
        r = requests.get(url, timeout=10, headers={"User-Agent": "bedrock-agent/1.0"})
        titles   = re.findall(r"<title>(.*?)</title>", r.text, re.DOTALL)[1:]
        summaries = re.findall(r"<summary>(.*?)</summary>", r.text, re.DOTALL)
        if not titles:
            return "No arXiv papers found."
        out = []
        for i, (t, s) in enumerate(zip(titles, summaries), 1):
            out.append(f"{i}. **{t.strip()}**\n{s.strip()[:300]}...")
        return "\n\n".join(out)
    except Exception as e:
        return f"arXiv error: {e}"


@tool
def fetch_url(url: str, max_chars: int = 4000) -> str:
    """Fetch and read content from any public URL — APIs, docs, GitHub, articles."""
    try:
        r = requests.get(url, timeout=10,
                         headers={"User-Agent": "Mozilla/5.0"})
        ct = r.headers.get("content-type", "")
        if "json" in ct:
            data = r.json()
            if isinstance(data, list):
                items = [f"{i+1}. {json.dumps(item)[:120]}" for i, item in enumerate(data[:30])]
                return "\n".join(items)
            return json.dumps(data, indent=2)[:max_chars]
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as e:
        return f"Fetch error: {e}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Use for any calculation or unit conversion."""
    try:
        allowed = set("0123456789+-*/.() eE%")
        clean = expression.replace("^", "**").replace(",", "")
        if not all(c in allowed or c.isalpha() for c in clean):
            return "Invalid characters in expression."
        result = eval(clean, {"__builtins__": {}},
                      {"abs": abs, "round": round, "pow": pow,
                       "min": min, "max": max})
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"


@tool
def get_current_date() -> str:
    """Get the current date and time in UTC."""
    now = datetime.datetime.utcnow()
    return f"Current UTC date/time: {now.strftime('%A, %B %d, %Y at %H:%M:%S UTC')}"


TOOLS = [web_search, wikipedia_search, arxiv_search, fetch_url, calculate, get_current_date]
