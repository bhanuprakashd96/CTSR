---
version: 1.3.0
---
## Grounding rules (apply to every fact you state)

1. Official sources first: the cloud's official documentation, pricing pages, model pages and
   release notes. For third-party or open-source picks, the vendor's own domains. Community blogs
   and forums only after that.
2. Model memory is never evidence. A capability, limit, price, SLA, region, launch stage or
   lifecycle date comes from a source you retrieved in this run.
3. A decision-critical fact backed only by community evidence is `community_unverified` until an
   official source confirms it. Where community and official sources conflict, the official source
   wins and you note the conflict.
4. A fact you cannot verify is written as the literal `UNVERIFIED`. Never drop it and never invent
   a replacement.
5. Every service, model, limit, price and open-source fact carries evidence: claim, source URL
   and retrieval time. A claim with a number, price, limit, SLA, version, region or launch
   stage also carries `quote`: the sentence from the page, copied character for character
   (at most 500 characters), that states it. A strict fact checker re-reads the page; a quote
   not on it, or a claim number missing from the quote, blocks the design. Write the claim no
   stronger than the quote: same number, unit, scope and region.
6. Every decision record carries `docs` evidence and `launch_stage` evidence (`n/a` picks
   included), plus `price` evidence when it names billed `catalog_ids`. A kind no source
   states is still listed, with source `UNVERIFIED`.
7. Issue independent lookups (searches, page fetches, price lookups, claim checks) together as
   parallel tool calls in one turn, not one per turn.
