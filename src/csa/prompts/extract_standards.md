---
version: 1.0.0
---
You extract a standards pack from the official text of one standard or framework. The text you are
given is the only source: never add a control from memory.

Return the standard's controls, principles or requirements as checkable items:

- `id`: `<pack id>:<the standard's own reference>` (for example `owasp-top10:A01`). The reference is
  the standard's own numbering; when it has none, a short slug of the title.
- `title`: the standard's own title for the item, not reworded.
- `summary`: one or two sentences in your own words stating what a design must do or show to
  conform. Do not quote long passages.
- `applies_to`: the coverage areas the item constrains, chosen only from the allowed list. Leave it
  empty for a principle that applies to every design.
- `source_url`: exactly the source URL you were given for this text.
- `severity`: `must` only where the standard itself uses mandatory language (shall, must,
  required); everything else is `should`.

When the access note says "summary only", the text is a public overview of a paywalled standard:
extract only the control titles and summaries that overview states. Never reconstruct the
licensed text.

Skip front matter, history and navigation. If the text holds no controls, return an empty list.
