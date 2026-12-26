"""What the model is told: once for the whole conversation, and afresh with every message.

There are two kinds of instruction, kept apart. The persona, in persona.md,
says who the agent is, how it speaks and the rules that always hold. A skill,
under skills/, says what one kind of session is about. How any session is led
is in common/session/guide.md, which every skill shares. That guide says
nothing of how the record, a skill and the tools reach the model, which depends
on the framework the agent is built with: harness.md, beside this module, says
that, and is given with the guide.

They reach the model by three routes:

- The **system prompt** is the shared guide and the persona. It is the same for
  every request of a deployment, so the model's provider caches it. The
  persona's rules come last, because the model follows best what comes last.
- A **skill's instructions** are given by the Claude Agent SDK itself, which
  lists the skills and hands one over when the model takes it up with the
  Skill tool. Nothing here builds that.
- The **context** is what changes: the session record and the guidance for the
  current stage. It is given with every message a person sends, and what a tool
  call changes of it is given again after the call, so it always matches the
  record. It is added to the conversation and never rewritten, so what came
  before stays cached.

An agent may have no skills. It is then told its persona and nothing of
sessions.
"""

import re
from pathlib import Path

import loader
from common.session import summary
from common.session.summary import NO_SESSION, summarise

PERSONA = (Path(__file__).parent / "persona.md").read_text(encoding="utf-8").strip()
# How to lead a session of any skill: starting, moving between stages, hints,
# notes, staying quiet and finishing. A skill adds what is particular to it.
GUIDE = (Path(summary.__file__).parent / "guide.md").read_text(encoding="utf-8").strip()
# How the session record, a skill's instructions and the tools reach the model
# in this agent. It goes with the guide, and is the agent's own, not shared.
HARNESS_GUIDE = (Path(__file__).parent / "harness.md").read_text(encoding="utf-8").strip()


def _name(persona):
    """Return what the agent is called: the persona's first heading."""
    heading = re.search(r"^# +(.+?)\s*$", persona, re.MULTILINE)
    if not heading:
        raise RuntimeError("persona.md must begin with a heading that is the agent's name.")
    return heading.group(1)


AGENT_NAME = _name(PERSONA)

QUIET_MARKER = "[[quiet]]"
MAY_STAY_QUIET = "[You may stay quiet]"
REPLY_REQUIRED = "[A reply is required]"
REPLY_REQUIRED_NUDGE = "A reply is required."


def build_system_prompt(skills=None, extensions=()):
    """Return the system prompt: how a session is led, and the persona.

    It does not depend on the conversation, so it is the same on every request.

    extensions are the optional parts of the agent (see main.EXTENSIONS). Each
    may add a section to the guide. An agent with no skills is given only the
    sections of those parts that work without a session.
    """
    skills = loader.SKILLS if skills is None else skills
    parts = []
    if skills:
        guides = [GUIDE, HARNESS_GUIDE] + [extension.guide for extension in extensions if extension.guide]
        parts.append("# LEADING A SESSION\n\n" + "\n\n".join(guides))
    else:
        guides = [extension.guide for extension in extensions
                  if extension.guide and getattr(extension, "without_session", False)]
        if guides:
            parts.append("# WHAT ELSE YOU CAN DO\n\n" + "\n\n".join(guides))
    parts.append("# PERSONA\n\n" + PERSONA)
    return "\n\n".join(parts)


def turn_context(record, repositories=None, thread_ends_at=None, warn_end=False, skills=None,
                 extensions=()):
    """Return what the model is told of the conversation as it stands, as one text, or "" for nothing."""
    return "\n\n".join(turn_sections(record, repositories, thread_ends_at, warn_end, skills, extensions))


def turn_sections(record, repositories=None, thread_ends_at=None, warn_end=False, skills=None,
                  extensions=()):
    """Return what the model is told of the conversation as it stands, as a list of sections.

    A pure function of its arguments, so that it can be called whenever the
    record may have changed, and compared with what the model was last told.
    The sections are apart because the record changes far more often than the
    guidance for a stage, which need not be told again each time.

    With skills it is the session record and, in a session, where the skill's
    instructions come from and the guidance for the current stage. Without, it
    is only what is still true of a conversation: the repositories read in it
    and when its thread ends.
    """
    skills = loader.SKILLS if skills is None else skills
    if not skills:
        about = [line for line in summarise(None, repositories, thread_ends_at).splitlines()
                 if line != NO_SESSION]
        return ["# THIS CONVERSATION\n\n" + "\n".join(about)] if about else []
    told = [summarise(record, repositories, thread_ends_at, warn_end)]
    told += [line for extension in extensions for line in extension.lines(record)]
    skill = skills.get(record["skill"]) if record else None
    if skill:
        told.append(
            f"The session follows the skill {skill.qualified_name}. If its instructions are not "
            "already in this conversation, take the skill up with the Skill tool before you reply."
        )
    parts = ["# SESSION RECORD\n\n" + "\n".join(told)]
    if skill and record["stage"] in skill.stages:
        parts.append(f"# CURRENT STAGE: {record['stage']}\n\n{skill.reference(record['stage'])}")
        # An optional part may add a section for the stage, after the skill's
        # own guidance for it: the workspace adds the repository's own skill
        # for a stage that follows one. Nothing else is ever placed here.
        for extension in extensions:
            section = getattr(extension, "stage_section", None)
            added = section(record) if section else None
            if added:
                parts.append(added)
    return parts


def user_message(prompt, speaker_name, quiet_allowed):
    """Return the message as the model is given it: who wrote it, and whether a reply is needed."""
    marker = MAY_STAY_QUIET if quiet_allowed else REPLY_REQUIRED
    return f"[From: {speaker_name}] {marker}\n{prompt}"


def system_message(text):
    """Return a message that comes from the system and not from a person, as the model is given it."""
    return f"[From the system, not a person] {REPLY_REQUIRED}\n{text}"


def is_quiet(text):
    """Say whether a reply is the quiet marker and nothing else."""
    return text.strip() == QUIET_MARKER


def without_marker(text):
    """Return a reply with the quiet marker taken out."""
    return text.replace(QUIET_MARKER, "").strip()
