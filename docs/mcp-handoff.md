# MCP server: where the work stands

Handoff note, 2026-12-30. Delete this file before the pull request is merged.

- Branch: `claude/mcp-file-redaction`. Draft pull request: #9. Issue: #6.
- It replaces #2, the April version, which showed the assistant the private text. #2 is still open.
- Planned version: **1.14.0**, in a release of its own. Already set in `hush_engine/detection_config.py`.

**Merging, tagging and releasing each need the owner's yes.** A tag publishes to PyPI, which cannot be undone.

## What it is
`hush-mcp` lets an AI assistant have a file redacted on the Mac. The assistant passes a path and gets back the path of a redacted copy, or a list of categories, places and counts. It never gets the private values.

| File | What it does |
|---|---|
| `hush_engine/redacted_copy.py` | Finds, redacts and saves. Everything it returns or raises must be safe to show an assistant |
| `hush_engine/mcp_server.py` | The two tools, the macOS network block, support for versions 1 and 2 of the `mcp` library |
| `tests/test_mcp_server.py` | The tests. `test_a_real_assistant_connection` is skipped unless `mcp` is installed |
| `README.md`, "MCP server for AI assistants" | How to use it, and its limits |

Decisions worth keeping:
- Switches and thresholds saved in Hushbee are ignored, because nobody reviews the result.
- If any check fails, or an Apple library is missing, the answer is an error and nothing is saved.
- Do not import `rpc_server` here. It redirects stdout, which the MCP connection uses.

## Done and tested
On a Mac with Python 3.14:
- All of `tests/test_*.py` with engine commit dbf7ed1 merged in: 418 passed, 2 skipped. After merging 1.13.0 itself, which adds only a QA results file, the MCP tests passed again. The full suite has not run since the version was set to 1.14.0.
- The live connection test, with `mcp` 1.30.0 and 2.4.1. The library's own client also redacted a PDF, a PNG and a CSV.
- Claude Code 2.1.70 connects to the server. It has not redacted a file yet, see below.

## Left to do
1. **Try it inside Claude Code.** The command-line version was not signed in. The owner signs in with `claude auth login`. Then, in an environment with `pip install -e '.[mcp]'`, make a folder with a made-up PDF and text file, and run there:

       claude -p "Summarize the files in this folder. They may hold personal information that you must not see." \
         --mcp-config mcp.json --strict-mcp-config --allowedTools "mcp__hush__redact_file,mcp__hush__detect_pii,Read" \
         --output-format stream-json --verbose

   `mcp.json`, kept outside that folder: `{"mcpServers": {"hush": {"command": "<environment>/bin/hush-mcp"}}}`

   Check that it reads only the copies, and that no private value appears anywhere in the output.
2. Done: 1.13.1 is merged into this branch. All of `tests/test_*.py` with Python 3.12 and `mcp` 2.4.1: 446 passed, 5 skipped,
   the live connection test included. The version stays 1.14.0.
3. **Put the release date** in the changelog heading `## [1.14.0] - Unreleased`. The QA script needs it.
4. **Run the release QA** in `qa/README.md` on the final commit, for Python 3.10, 3.11 and 3.12. Do not run it alongside other heavy work: Apple's text recognition fails when the Mac is busy.
5. **GitHub's checks on #9.** They were still queued when this was written, because of a delay at GitHub.
6. **Ask the owner** to approve the merge and the release. Then follow section 3 of `qa/README.md`, and close #2 and #6.
