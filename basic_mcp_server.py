from fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("Basic Server")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Adds two numbers together."""
    return a + b

@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiplies two numbers."""
    return a * b

@mcp.resource("greeting://{name}")
def greeting(name: str) -> str:
    """Returns a personalized greeting."""
    return f"Hello, {name}! Welcome to the MCP server."

if __name__ == "__main__":
    # This allows running the server via stdio (standard for MCP clients like Claude Desktop)
    mcp.run()
