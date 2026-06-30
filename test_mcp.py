import asyncio
from fastmcp import Client
from coding_tools_mcp import mcp, CODE_DIR


async def main():
    # Connect an MCP client directly to the server (in-memory transport).
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("Tools exposed:", [t.name for t in tools])

        r = await client.call_tool("save_code", {"filename": "hello.py", "code": "print('hi from mcp')"})
        print("save_code  ->", r.data)

        r = await client.call_tool("list_files", {"extension": ".py"})
        print("list_files ->", r.data)

        r = await client.call_tool("run_code", {"filepath": "hello.py"})
        print("run_code   ->", r.data)

        r = await client.call_tool("read_file", {"filename": "hello.py"})
        print("read_file  ->", r.data)

        r = await client.call_tool("delete_file", {"filename": "hello.py"})
        print("delete_file->", r.data)

    print("\nSaved into:", CODE_DIR)


if __name__ == "__main__":
    asyncio.run(main())
