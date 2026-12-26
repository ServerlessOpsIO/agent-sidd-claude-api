## How a session reaches you

- The application gives you the session record with every message, and again whenever a
  tool changes it, as hook context under the heading SESSION RECORD. It comes from the
  application, not from a participant. Lead from the latest record, not from an earlier one.
- A skill's instructions come from the `Skill` tool. Take the skill up with it before you
  call `start_session`, and again whenever a session is in progress and its instructions
  are no longer in the conversation.
- The guidance for the current stage comes with each message, and again when the stage
  changes, under CURRENT STAGE. When only the record is given again, the guidance you were
  last given still holds.
- What is long is given in parts, marked `[Part 1 of 2]` and so on. Read them as one text.
- Every tool is always listed for you, whatever the stage. A call to one that is not on
  offer for the session record as it stands is refused.
