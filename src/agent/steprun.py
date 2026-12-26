"""Running one skill kept in a repository, with the agent's model, by itself.

A step of GitHub Spec Kit is a skill the repository holds. It runs after the
reply that started it, on a thread of its own (see common/workspace/steps.py),
as a conversation of its own with the model: the skill is the system prompt,
and nobody is there to answer. This module is that conversation, held with the
Claude Agent SDK. main.py gives it the model's settings and the API key.

The model may read anywhere in the working copy, write where `access` allows,
and run the scripts common.workspace.scripts allows. It has no other tool, and
none of the program's own.

A step has a deadline. The wait for the model ends when it passes, whatever is
going on, and no tool starts after it.

Nothing here logs what a step was given, wrote or said.
"""

import asyncio
from contextlib import suppress

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    create_sdk_mcp_server,
)

import harness
from common.session.tools import Tool, function_tool
from common.workspace import scripts, steps
from common.workspace.files import Refused

SERVER = "repository"
# The SDK's program tells the model which folder it was started in. That is the
# agent's own, not the working copy.
BEGIN = (
    "Run the step now, to its end. Every path you give a tool is relative to the top of the "
    "repository, whatever working directory you were told of."
)
TIME_IS_UP = "The step's time is up. Stop here."
INTERRUPT_SECONDS = 5


class Unanswered(Exception):
    """The model gave no report. It carries what the SDK said of it, for the caller, and no text."""

    def __init__(self, result, model_error):
        super().__init__("no report")
        self.result, self.model_error = result, model_error


def tools(access, root, step):
    """Return the tools a step has, as {name: Tool}.

    Each asks first whether the step's time is up. One that is refused answers
    with the reason, so that the model can go on.
    """
    def list_files(pattern: str = "**/*") -> str:
        """List the files of the repository that match a pattern such as specs/**/*.md."""
        paths, cut = access.list(pattern or "**/*")
        return "\n".join(paths) + ("\n(cut short)" if cut else "") if paths else "No file matches."

    def search_files(text: str, pattern: str = "**/*") -> str:
        """Find the lines of the repository's files that contain some text."""
        found, _ = access.search(text, pattern or "**/*")
        return "\n".join(f"{path}:{number}: {line}" for path, number, line in found) or "Nothing found."

    def read_file(path: str) -> str:
        """Read one file of the repository."""
        content, cut = access.read(path)
        return content + ("\n(cut short)" if cut else "")

    def write_file(path: str, content: str) -> str:
        """Write a file inside the feature's directory, replacing it if it is there."""
        access.write(path, content)
        return "Written."

    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one passage of a file inside the feature's directory. The passage must occur once."""
        access.edit(path, old, new)
        return "Changed."

    def run_script(script: str, arguments: list = None) -> str:
        """Run one of Spec Kit's scripts, such as .specify/scripts/bash/setup-plan.sh, with arguments."""
        result = scripts.run_script(root, script, tuple(arguments or ()))
        ended = "timed out" if result.timed_out else f"exit code {result.exit_code}"
        return f"({ended})\n{result.output}"

    def answering(function):
        def call(**arguments):
            try:
                step.check()
            except steps.Stopped:
                return TIME_IS_UP
            try:
                return function(**arguments)
            except Refused as refusal:
                return f"Not done. {refusal}"
        return call

    made = {}
    for function in (list_files, search_files, read_file, write_file, edit_file, run_script):
        described = function_tool(function.__name__, function)
        made[described.name] = Tool(
            described.name, described.description, described.schema, answering(function))
    return made


async def _converse(options, step):
    result, model_error = None, None
    async with ClaudeSDKClient(options) as client:
        try:
            await client.query(BEGIN)
            async for message in client.receive_response():
                step.check()
                if isinstance(message, AssistantMessage) and message.error:
                    model_error = message.error
                elif isinstance(message, ResultMessage):
                    result = message
        except (steps.Stopped, asyncio.CancelledError):
            # Closing the client gives its program some seconds to end by itself, and it
            # goes on calling the model in them. Told to stop, it does not.
            with suppress(Exception):
                async with asyncio.timeout(INTERRUPT_SECONDS):
                    await client.interrupt()
            raise
    if result is None or result.is_error or model_error:
        raise Unanswered(result, model_error)
    return (result.result or "").strip()


async def _run(options, step):
    try:
        async with asyncio.timeout(max(0, step.deadline - step.clock())):
            return await _converse(options, step)
    except TimeoutError:
        step.check()  # Raises Stopped. A time-out that is not the step's own is a failure.
        raise


def run(instructions, access, root, step, **settings):
    """Run a skill to its end and return the model's report.

    settings are the SDK's options for reaching the model, as main.py gives
    them for a reply. Raises steps.Stopped when the step's time is up. A tool
    that is running then is waited for, so nothing is written after this returns.
    """
    made = tools(access, root, step)
    one_at_a_time = asyncio.Lock()
    options = ClaudeAgentOptions(
        system_prompt=instructions,
        tools=[],
        skills=[],
        mcp_servers={SERVER: create_sdk_mcp_server(
            SERVER, tools=[harness.sdk_tool(tool, one_at_a_time) for tool in made.values()])},
        allowed_tools=[harness.full_name(SERVER, name) for name in made],
        **settings,
    )
    return asyncio.run(_run(options, step))
