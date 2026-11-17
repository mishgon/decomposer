"""Legacy search/access interface backed by Keenable's live web API."""
from typing import Annotated

from langchain.tools import tool
from pydantic import Field

from gyms.widesearch import tools as keenable


@tool
async def search(query: str, topk: Annotated[int, Field(ge=1, le=10)] = 3) -> str:
    """Search the web. Returns passages and URLs; topk is 1–10."""
    result = await keenable.with_errors(keenable.request)(
        endpoint="search", arguments={"query": query, "max_results": topk, "mode": "pro"})
    if isinstance(result, str):
        return result
    return "\n\n".join(f"[Doc {i+1}]({d['url']}):\n{d.get('snippet') or d.get('description') or ''}"
                       for i, d in enumerate(result.get("results", [])[:topk])) or "No search results are found."


@tool
async def access(url: str, access_token: Annotated[int, Field(ge=1, le=20000)] = 5000) -> str:
    """Read a web page by URL. access_token limits characters, from 1 to 20000."""
    result = await keenable.with_errors(keenable.request)(endpoint="fetch", arguments={"url": url})
    if isinstance(result, str):
        return result
    return (result.get("content") or "")[:access_token] or "No More Information is Found for this URL."


TOOLS = [search, access]
