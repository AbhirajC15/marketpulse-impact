# MarketPulse Impact v2 — labeling rubric

Task: each row is a headline, event, or forum/social post. Label how much the event could move financial markets (asset prices, rates, credit, volatility), NOT whether prices go up or down.

## Tiers (use the tier, not a score)
- 1 = Low Impact (score 1–20). No realistic market channel. Everyday life, local/personal news, sport, weather, recipes, celebrity, hobbies, personal finance chatter with no market-wide effect, local government routine.
- 2 = Moderately Low (21–40). Minor company or sector news with little spillover: routine product launch, small-cap update, in-line results, single small-business closure, local or regional economic item of small size, modest data release with no surprise.
- 3 = Medium (41–60). Notable but contained: a large-cap single-company surprise (big earnings miss/beat, CEO exit, product recall with cost), a sector-level regulatory or price move, a $1–10B deal, a mid-size bankruptcy, a national data surprise that moves one market, a meaningful but expected policy step.
- 4 = Moderately High (61–80). Broad and material: a multi-sector shock, megacap or index-heavy company crisis, a $10–100B+ merger or default, a central-bank surprise (50bp+ or unexpected pivot), national banking stress, broad tariffs or sanctions on a major economy, a commodity supply shock that moves oil/food markets.
- 5 = High (81–100). Systemic or global: financial crisis, bank runs spreading across institutions, sovereign default, recession declared, market crash of 10%+, war or pandemic-scale disruption, trillion-dollar scale losses or interventions.

## Scope (label one)
- global: worldwide or multi-country macro
- national: one country's economy, central bank, or national policy
- company: a named company, sector or industry
- local: a city, county, region, or local institution
- personal: an individual's life, hobby, or household

## Writing rules
- Write each row as a realistic input a user might paste: headline, wire-style sentence, tweet, forum post, reddit-style comment, text message, press release line, podcast summary, or a short paragraph.
- Vary length (4 to 60 words), register, sentence structure, vocabulary, and entities. Do not reuse a sentence frame more than twice. No placeholder tokens like {company}.
- Use dollar and percent figures naturally. Magnitude should match the tier: a $40M deal is not a systemic event.
- Border cases matter: a local bakery closing is Tier 2 not 1 if it is a supplier shock; a big layoff at a regional employer is Tier 2 or 3; a Fed hike of 25bp that was fully priced is Tier 3; a surprise 75bp is Tier 4.
- Do not include the tier number, the scope, or any explanation inside the text.
- Do not include the character "|" anywhere in the text. Do not use double quotes unless natural.

## Output format
One row per line, exactly: tier|scope|text
Example:
3|company|Chipmaker misses Q3 revenue estimates by 6% and cuts full-year guidance, shares slide 9% after hours.
