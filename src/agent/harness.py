"""The agent's tools as the Claude Agent SDK takes them.

The session engine in common/session describes a tool without naming a
framework (see Tool in common/session/tools.py). This module is where those
descriptions become in-process MCP tools of the SDK, and where it is said
which of them may be called.

The model is shown every tool of the agent on every call, so that what it is
sent stays the same and is cached. A call to a tool that is not on offer for
the session record as it stands is refused before it runs: main.py asks
allowed, from a hook the SDK calls before each tool.

Nothing here logs what a tool was given or what it answered.
"""

import asyncio
import logging

from claude_agent_sdk import SdkMcpTool, ToolAnnotations, create_sdk_mcp_server

from common.session import tools as session_tools
from common.session.tools import SOMETHING_WENT_WRONG

logger = logging.getLogger("agent")

# The MCP server that holds every tool but those made from a skill's
# session.yaml. Each skill has a server of its own, under its own name, for
# those: two skills may then both record a kind of entry called the same.
SERVER = "session"
NOT_ON_OFFER = (
    "That tool is not on offer at this point of the session. Use the tools of the "
    "current stage, as the session record gives it."
)
# The SDK's program puts a tool's answer in a file, and shows the model only its
# beginning, when it is longer than about 50,000 characters. The model has no tool
# that opens such a file, so each tool says it may answer with this much. A list of
# a large repository's files is the longest there is.
MAX_ANSWER_CHARS = 200_000
# It does the same with what a hook adds to the conversation, from 10,000
# characters. What is longer is given in pieces, each by a hook of its own.
PIECE_CHARS = 9_000
PIECES = 12
CUT = "\n\n[The rest did not fit and was left out. Say so if you need it.]"
# No file of this machine is put into the conversation. Without this, the SDK's
# program reads a file, or lists a folder, that a message names after an @, and a
# person's message may name anything: a repository's working copy, or the
# program's own environment, which holds the API key.
NO_LOCAL_FILES = ["Read(//**)"]


def sdk_tool(tool, one_at_a_time):
    """Return a Tool as a tool of the SDK.

    The tools change one record, so they run one after another, whatever the
    model asked for at once: one_at_a_time is the lock they share. A tool runs
    on a thread of its own, so that one that waits for GitHub does not hold up
    the conversation with the model.
    """
    async def handler(arguments):
        async with one_at_a_time:
            try:
                answer = await asyncio.to_thread(tool.call, **dict(arguments or {}))
            except Exception as error:  # A fault must not cost the reply, or reach a log with its text.
                logger.error("Tool %s failed: %s", tool.name, type(error).__name__)
                return {"content": [{"type": "text", "text": SOMETHING_WENT_WRONG}], "is_error": True}
        return {"content": [{"type": "text", "text": answer}]}
    return SdkMcpTool(tool.name, tool.description, tool.schema, handler,
                      ToolAnnotations(maxResultSizeChars=MAX_ANSWER_CHARS))


def servers(turn, tools):
    """Return the MCP servers that hold every tool of the agent, by server name.

    tools is what make_tools returned. One server holds those. Each skill has
    one of its own, under the skill's name, for the tools made from its
    session.yaml.
    """
    one_at_a_time = asyncio.Lock()

    def server(name, held):
        return create_sdk_mcp_server(name, tools=[sdk_tool(tool, one_at_a_time) for tool in held.values()])

    found = {SERVER: server(SERVER, tools)}
    for name, skill in turn.skills.items():
        found[name] = server(name, turn.entry_tools(skill.schema))
    return found


def full_name(server, name):
    """Return a tool's name as the model is given it."""
    return f"mcp__{server}__{name}"


def all_names(turn, tools):
    """Return the full name of every tool the servers hold, for the SDK to let them run."""
    names = [full_name(SERVER, name) for name in tools]
    for skill_name, skill in turn.skills.items():
        names += [full_name(skill_name, name) for name in turn.entry_tools(skill.schema)]
    return names


def allowed(turn, called, tools, record, always=()):
    """Say whether a tool, by its full name, is on offer for the record as it stands.

    always names tools that are on offer whatever the session's state. A tool
    made from a skill's session.yaml is on offer only in a session of that skill.
    """
    on_offer = session_tools.current_tools(turn, tools, record, always)
    for name in tools:
        if called == full_name(SERVER, name):
            return name in on_offer
    if record is not None:
        prefix = full_name(record["skill"], "")
        if called.startswith(prefix):
            name = called[len(prefix):]
            return name in on_offer and name in turn.entry_tools(record.schema)
    return False


def pieces(text):
    """Return a text in pieces no longer than PIECE_CHARS, cut between lines where it can be.

    There are never more than PIECES. What does not fit in them is left out, and
    the last piece says so.
    """
    found = []
    while text:
        if len(text) <= PIECE_CHARS:
            found.append(text)
            break
        end = text.rfind("\n", 1, PIECE_CHARS) + 1 or PIECE_CHARS
        found.append(text[:end])
        text = text[end:]
    if len(found) > PIECES:
        found = found[:PIECES]
        found[-1] = found[-1][:PIECE_CHARS - len(CUT)] + CUT
    return found


def telling_hooks(event, telling):
    """Return hooks that together put before the model what telling returns, however long.

    telling is asked once for each event, and returns a text or "". The hooks of
    one event run at the same time and the model is given their pieces in the
    order they answer, so each waits for the one before it.
    """
    under_way = {}

    def hook_for(number):
        async def hook(hook_input, tool_use_id, context):
            # Events of several tool calls may overlap. A call's identifier tells them apart.
            held = under_way.get(tool_use_id)
            if held is None:
                held = under_way[tool_use_id] = {
                    "text": asyncio.ensure_future(telling()),
                    "answered": [asyncio.Event() for _ in range(PIECES)], "left": PIECES,
                }
            try:
                found = pieces(await held["text"])
                if number:
                    await held["answered"][number - 1].wait()
                if number >= len(found):
                    return {}
                text = found[number]
                if len(found) > 1:
                    text = f"[Part {number + 1} of {len(found)}]\n{text}"
                return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}
            finally:
                held["answered"][number].set()
                held["left"] -= 1
                if not held["left"] and under_way.get(tool_use_id) is held:
                    del under_way[tool_use_id]
        return hook

    return [hook_for(number) for number in range(PIECES)]
