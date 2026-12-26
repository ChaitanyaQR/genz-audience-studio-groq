"""In-memory FastMCP tool verification (no live Azure key or running server needed)."""

from __future__ import annotations

import asyncio

from fastmcp import Client

from mcp_server import mcp


async def main() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("Registered MCP tools:", [t.name for t in tools])

        status = await client.call_tool("check_engine_status", {})
        print("check_engine_status ->", status.data)

        filters = await client.call_tool("get_persona_filter_options", {})
        print("filter options ->", filters.data)

        personas = await client.call_tool("list_personas", {"gender": "Female", "limit": 5})
        print(f"list_personas (Female, top 5) -> {[p['display_label'] for p in personas.data]}")

        tests = await client.call_tool("list_concept_tests", {"owner_email": "maya@studio.demo"})
        print(f"Maya's seeded tests -> {[t['name'] for t in tests.data]}")

        if tests.data:
            tid = tests.data[0]["test_id"]
            res = await client.call_tool("get_test_results", {"test_id": tid})
            print(f"Test {tid} concepts -> {[c['name'] for c in res.data['concepts']]}")
            chat = await client.call_tool(
                "chat_with_persona_tool",
                {
                    "test_id": tid,
                    "concept_id": "c1",
                    "persona_id": 1,
                    "message": "What price feels fair to you?",
                    "demo_mode": True,
                },
            )
            print("Demo chat reply ->", chat.data["reply"][:140])

    print("\nALL FastMCP in-memory checks PASSED.")


if __name__ == "__main__":
    asyncio.run(main())
