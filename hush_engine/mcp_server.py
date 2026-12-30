"""MCP server that lets an AI assistant have files redacted on this Mac.

    pip install hush-engine[mcp]
    claude mcp add hush -- hush-mcp

The assistant passes a file path and gets back the path of a redacted copy, or
a list of categories. It never gets the private values. The server talks to
the assistant over stdin and stdout, and macOS blocks it from the network.
"""

import os
import signal
import sys
from typing import Any, Dict

# The same block Hushbee puts around the engine
OFFLINE_PROFILE = (
    '(version 1)(allow default)(deny network* (remote ip))'
    '(deny network-outbound (literal "/private/var/run/mDNSResponder"))'
)


def go_offline() -> None:
    """Restart this program with the network blocked. Stops if that is impossible."""
    if os.environ.get("HUSH_MCP_OFFLINE") == "1":
        return
    if not os.path.exists("/usr/bin/sandbox-exec"):
        sys.exit("hush-mcp needs macOS, which can block it from the network.")
    # Apps start servers with a short PATH, without the Homebrew folders the PDF tools are in
    env = {**os.environ, "HUSH_MCP_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
           "PATH": os.environ.get("PATH", "/usr/bin:/bin") + ":/opt/homebrew/bin:/usr/local/bin"}
    os.execve("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", OFFLINE_PROFILE,
                                        sys.executable, "-m", "hush_engine.mcp_server"], env)


def build():
    try:
        from mcp.server.mcpserver import MCPServer  # version 2
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer  # version 1
            from mcp.server.fastmcp.exceptions import ToolError
        except ImportError:
            sys.exit("hush-mcp needs the MCP library. Install it with: pip install 'hush-engine[mcp]'")
    from . import redacted_copy

    server = MCPServer("hush", instructions=(
        "Use redact_file before opening a document that may hold personal information, then read only the "
        "redacted copy. Do not open the original. Detection can miss things, so say so if it matters."))

    def answer(work, path: str) -> Dict[str, Any]:
        problem = ""
        try:
            return work(path)
        except redacted_copy.CannotRedact as e:
            problem = str(e)
        raise ToolError(problem)

    @server.tool()
    def redact_file(path: str) -> Dict[str, Any]:
        """Save a copy of a file with personal information removed, and return the path of the copy.

        Read the copy, not the original. The original is not changed. Give the full path of a PDF, image,
        spreadsheet (.csv, .xlsx) or UTF-8 text file (.txt, .md, .log). Also returns what was removed, as
        categories, places and counts.
        """
        return answer(redacted_copy.redact_file, path)

    @server.tool()
    def detect_pii(path: str) -> Dict[str, Any]:
        """List the categories of personal information in a file, with places and counts, without the values.

        Takes the same files as redact_file and saves nothing.
        """
        return answer(redacted_copy.find_private, path)

    return server


def _stop(signum, frame):
    """Delete this process's temporary page images, then end the way the signal asks."""
    from .ui.file_router import remove_temp_folder
    remove_temp_folder()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def main() -> None:
    go_offline()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)
    build().run()


if __name__ == "__main__":
    main()
