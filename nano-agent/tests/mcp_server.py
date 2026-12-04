"""A real SDK stdio server for a cost-free transport integration test."""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("nano-agent-test")


@mcp.tool()
def echo(text: str) -> str:
    return text


if __name__ == "__main__":
    mcp.run(transport="stdio")
