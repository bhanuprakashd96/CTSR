---
name: meeting-minutes
description: Write architecture review board minutes that record each objection, response and ruling, with dissent and open items preserved verbatim.
---
# Meeting minutes

## Structure
1. **Header**: design version, date, attendees (stakeholder roles and process critics), chair.
2. **Agenda**: decisions or areas reviewed this round.
3. **Per decision**: record id, objection (raiser, text), response or revision, ruling and the
   reasoning, status (`passed`, `revised`, `arbiter_ruled`, `human_open`).
4. **Dissent**: the dissenting view stated in its own words, attached to the record.
5. **Sign-offs**: each accountable stakeholder: signed, or withheld with the objection verbatim.
6. **Action items**: owner, due stage, the record or artefact it changes.
7. **Open risks**: everything unresolved at the round limit.

## Rules
- Minutes record what was said and ruled; never rewrite an objection to make it milder.
- Human objections and imported real-stakeholder objections are listed with the rebuttal and whether
  it was accepted; they are never shown as overruled.
- Be concise: a line per exchange, ids instead of restating records.
