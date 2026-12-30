"""Builds the labelled MarketPulse Impact dataset.

Provenance (be honest about this in the UI and README):
  * HAND  - 20 headlines per tier, written by the project author and labelled
            with the rubric below. Not scraped from a news archive.
  * TEMPLATE - 80 per tier, generated from phrase/entity banks by this script
            (seeded, deduplicated). They widen vocabulary coverage but share
            sentence structure with each other.
  * BLIND - 10 per tier, hand-written in a different register (forum posts,
            social posts, wire-style one-liners). Never used for training or
            model selection; reported separately as a harder check.

Tier rubric (1-100 scale, five tiers):
  1 Low Impact (1-20)           everyday / non-financial / viral / minor local
  2 Moderately Low (21-40)      niche industry, small regional openings, minor product changes
  3 Medium (41-60)              mid-sized company earnings, local policy, moderate sector trends
  4 Moderately High (61-80)     Fortune 500 surprises, tariffs, OPEC output, major mergers
  5 High (81-100)               systemic macro shocks, central bank hikes, recessions, banking collapses
"""
import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
random.seed(42)

HAND = {
    1: [
        "Cat video of a dog riding a skateboard goes viral with 10 million views",
        "Local high school wins regional science fair with volcano project",
        "Town council approves new dog park bench design",
        "Celebrity shares recipe for banana bread on social media",
        "City library extends weekend hours for summer reading program",
        "Community garden hosts annual tomato festival this weekend",
        "Man rescues kitten from tree in suburban neighborhood, video trends online",
        "Local bakery wins best cupcake award at county fair",
        "Viral TikTok dance challenge spreads among teenagers",
        "Weather: light rain expected across the county on Tuesday",
        "Marathon runner finishes race dressed as a giant banana",
        "Museum unveils exhibit of antique teapots downtown",
        "Neighborhood cat becomes internet sensation after escaping from pet store",
        "School announces new lunch menu with more vegetables",
        "Pet parrot learns to say ten new words, owner posts clip",
        "Local choir performs holiday concert at community center",
        "Beloved mascot retires after 20 years at minor league ballpark",
        "Teen posts prank video of friends hiding in a grocery cart",
        "Hikers spot rare bird species in state park trail",
        "Ice cream shop introduces seasonal flavor inspired by a movie",
    ],
    2: [
        "Family-owned hardware store opens second location in suburb",
        "Regional craft brewery launches seasonal pumpkin ale in three states",
        "Software company releases minor update adding dark mode to note app",
        "Boutique coffee roaster announces new single-origin blend",
        "Small logistics firm in Ohio adds two regional delivery routes",
        "Niche fertilizer maker expands production line at rural plant",
        "Local dental clinic chain opens new office in midsize city",
        "Mid-sized footwear brand refreshes packaging design for spring line",
        "Trade association publishes annual newsletter on packaging standards",
        "Regional airline adds seasonal flight from small airport to resort city",
        "Specialty bicycle shop chain rolls out loyalty app in two cities",
        "Organic snack startup raises $2 million seed round from local investors",
        "Municipal water utility approves minor pipe maintenance schedule",
        "Veterinary practice group acquires two clinics in a single state",
        "Video game studio delays minor expansion pack by one month",
        "Regional grocery chain opens its first store with self-checkout only",
        "Furniture retailer launches online configurator for custom sofas",
        "Chemical distributor in Texas adds warehouse space for niche solvents",
        "Industry survey finds small wineries adopting solar panels",
        "Local solar installer hires forty technicians for county projects",
    ],
    3: [
        "Mid-cap retailer beats quarterly earnings estimates by two cents per share",
        "Regional bank reports steady deposit growth and flat net interest margin",
        "State passes modest tax credit for electric vehicle chargers",
        "City council raises parking fees in downtown business district",
        "Mid-size regional airline posts quarterly profit on higher load factors",
        "Packaged food maker cuts guidance slightly citing softer demand in one segment",
        "County approves zoning change allowing new warehouse near highway",
        "Semiconductor equipment supplier reports moderate order growth in quarter",
        "Trucking company reports rising fuel costs pressure on third-quarter margins",
        "Homebuilder sales hold steady as mortgage rates drift sideways",
        "Mid-sized biotech announces topline trial results in line with expectations",
        "State increases minimum wage for hospitality workers starting next year",
        "Mid-cap software firm posts revenue growth of 9 percent, shares flat after hours",
        "Local utility proposes a modest rate increase pending regulator review",
        "Restaurant chain says same-store sales rose 3 percent, in line with forecasts",
        "Sector trend: rising demand for industrial robotics in mid-sized factories",
        "Regional steel producer announces plan to idle one of its minor mills",
        "City transit agency approves budget with small fare adjustment",
        "Mid-cap insurer reports higher claims in its homeowners book",
        "Mid-sized shipping firm signs multi-year contract with regional retailer",
    ],
    4: [
        "Apple shares jump 8 percent after iPhone revenue beats estimates by a wide margin",
        "Fortune 500 retailer slashes annual profit forecast after holiday sales miss",
        "US announces 25 percent tariffs on steel imports from several trading partners",
        "OPEC+ agrees to cut crude output by 1 million barrels per day",
        "Pharmaceutical giant agrees to $30 billion acquisition of biotech rival",
        "Major automaker warns of tariff costs that could shave billions from profit",
        "Tech conglomerate reports surprise quarterly loss after write-down",
        "Fortune 500 chipmaker guides revenue far above consensus on AI demand",
        "Trade talks collapse as Washington threatens new tariffs on electronics imports",
        "Saudi Arabia announces surprise cut to oil production for next quarter",
        "Global media company agrees to merge with streaming rival in $20 billion deal",
        "Retail giant misses earnings estimates and cuts full-year outlook, stock sinks 12 percent",
        "European Union imposes retaliatory tariffs on American agricultural goods",
        "Merger of two major railroads faces antitrust review in federal court",
        "Oil cartel hints at further output adjustments after price slump",
        "Defense contractor wins landmark contract worth $15 billion, raises guidance",
        "Major airline posts first annual loss since pandemic after fuel price spike",
        "Big bank acquisition of regional lender creates a top-five national franchise",
        "China retaliates with tariffs on US soybeans and autos",
        "Global consumer goods firm reports earnings 20 percent above forecasts",
    ],
    5: [
        "Federal Reserve raises interest rates by 75 basis points in surprise emergency hike",
        "Major bank collapses overnight, triggering run on deposits across the banking sector",
        "Economy contracts for third straight quarter as nation enters official recession",
        "Stock market crashes 20 percent in a week as global financial panic spreads",
        "Central bank hikes policy rate to 10 percent to combat runaway inflation",
        "Credit markets freeze as interbank lending halts amid systemic bank failures",
        "Unemployment surges to 15 percent as banks close and businesses shutter, echoing the Great Depression",
        "Sovereign default on national debt sparks contagion across emerging markets",
        "Global financial crisis deepens as several large lenders are nationalized",
        "Bank run forces government to freeze withdrawals at major institutions",
        "Central bank announces unprecedented rate hike of 300 basis points",
        "Nation's currency collapses after debt default, inflation hits 200 percent",
        "Lehman-style bankruptcy of a systemically important investment bank rattles global markets",
        "Recession declared as GDP falls sharply and credit tightens across the economy",
        "Deflationary spiral takes hold as prices fall and banks fail",
        "Oil supply shock from war in major producing region sends global inflation soaring",
        "Financial system faces liquidity crisis as money markets seize up",
        "Emergency rate cut to zero and bailout package announced after banking collapse",
        "Systemic shock as payment system outage halts trade across major economies",
        "Global recession warning as world trade volumes fall sharply for a second year",
    ],
}

# Blind set: different register, never trained on, reported separately.
BLIND = {
    1: [
        "lol my cat just knocked my coffee off the desk again, 3k upvotes on this thread",
        "Our neighborhood Christmas lights contest is on Saturday, bring cocoa!",
        "Local elementary school's bake sale raised $400 for new library books",
        "Pics from the county fair: the llama show was the highlight",
        "Man recreates a famous movie scene with his golden retriever, video hits the front page",
        "Downtown farmers market adds a second Sunday this summer",
        "Student's science project on bee migration wins local honors",
        "Weather nerd posts timelapse of a thunderstorm over the lake",
        "City update: streetlights on Elm Street will be painted next week",
        "Meme of the week: my dog judging me from the couch",
    ],
    2: [
        "Anyone tried the new cold-brew line from that small roaster in Portland? Local distributor just added it",
        "Our town's independent pottery studio is moving to a bigger space on Main",
        "Niche software for dental labs got a minor UI refresh, changelog attached",
        "Regional trucking outfit launches a Tuesday-Thursday route between two midsize cities",
        "Small-batch hot sauce maker secures shelf space in 40 regional grocers",
        "Mid-sized greenhouse supplier expands its seed catalog for local nurseries",
        "Independent bookstore chain opens a third branch in a college town",
        "Specialty machining shop in Michigan adds one new CNC mill",
        "Cosmetics startup for sensitive skin rolls out a new travel-size lineup",
        "Rural co-op announces minor fee change for fertilizer deliveries next season",
    ],
    3: [
        "Mid-cap logistics firm's quarterly revenue came in near consensus; shares barely moved",
        "Our state legislature approved a modest sales tax exemption for farm equipment",
        "Regional lender says loan delinquencies ticked up slightly but remain manageable",
        "County supervisors vote to adjust the landfill tipping fee by a small margin",
        "Midsize chipmaker warns of softer PC demand in its mature product segment",
        "Specialty retailer posts comparable sales up 2.5 percent, reaffirms guidance",
        "Regional hospital operator reports flat margins and modest volume growth",
        "City plans to add a protected bike lane on one corridor, funded from existing budget",
        "Mid-sized dairy producer posts profit in line with analysts' estimates",
        "Industry report: moderate uptick in demand for commercial solar in mid-sized markets",
    ],
    4: [
        "Breaking: Washington confirms 15% duties on Chinese solar panels, effective next month",
        "Oil ministers agree to trim output quotas in a move that surprised traders",
        "Megacap software company's quarterly revenue crushes forecasts; guidance raised sharply",
        "Two of the largest US rail operators announce a merger worth tens of billions",
        "Auto giant cuts 2027 profit outlook citing steel tariffs and weak China sales",
        "Global drugmaker posts earnings well above estimates on a blockbuster launch",
        "Trade war escalates as new levies hit auto parts from Mexico",
        "Big pharma buys gene therapy biotech for $9 billion in cash",
        "Retail behemoth reports earnings miss, shares plunge in premarket",
        "Chipmaker's surprise profit beat drives sector-wide rally",
    ],
    5: [
        "Central bank's shock 100 basis point hike sends bond yields soaring worldwide",
        "Three mid-size banks seized by regulators in a single day as depositors flee",
        "Output falls for a fourth consecutive quarter; economists declare a deep recession",
        "Global equities lose a fifth of their value in weeks; circuit breakers trigger repeatedly",
        "Sovereign debt default forces emergency capital controls and a bank holiday",
        "Interbank lending freezes; central banks scramble for emergency liquidity",
        "Unemployment hits 20 percent as bank failures cascade through the economy",
        "Government nationalizes two systemically important banks after a run on deposits",
        "Inflation spikes to 150 percent and the central bank responds with emergency hikes",
        "Payment network outage halts cross-border settlement; markets seize up",
    ],
}

# ---------- template banks (generate the 80-per-tier bulk) ----------

def t1_pool():
    subj = ["A local dog", "A teenager", "A grandmother", "A street musician", "A cooking blogger",
            "A park ranger", "A school choir", "A retired teacher", "A bakery owner", "A toddler"]
    act = ["posts a funny video that goes viral", "shares a heartwarming clip with millions of views",
           "performs a dance at the county fair", "wins a local trivia night",
           "rescues a stray cat from a storm drain", "tries an unusual snack challenge on social media",
           "gets stuck on a ferris wheel and the crowd cheers"]
    places = ["Riverside", "Maple Creek", "Lakeview", "Oak Hollow", "Pine Ridge"]
    events = ["the annual pie contest", "a library reading night", "a street fair",
              "the spring plant sale", "a community clean-up day"]
    return ([f"{s} {a}" for s in subj for a in act] +
            [f"{p} hosts {e} with record turnout" for p in places for e in events])

def t2_pool():
    types = ["A family-owned bakery chain", "A regional cabinet maker", "A boutique skincare brand",
             "A local printing company", "A mid-sized pet food startup", "A small HVAC contractor",
             "A specialty tea importer", "A rural feed supplier"]
    acts = ["opens a second storefront in a nearby town", "launches a seasonal product line",
            "hires eight new staff for its expansion", "adds a delivery route in the metro area",
            "rebrands its packaging for regional shops", "raises a small seed round from angel investors",
            "releases a minor app update with new filters"]
    inds = ["packaging", "greenhouse", "tooling", "dental lab", "craft distillery", "signage"]
    acts2 = ["expands its warehouse for niche product lines", "signs a distribution deal with three regional retailers",
             "introduces a minor product variant for local customers", "opens a satellite office in a midsize city"]
    return ([f"{t} {a}" for t in types for a in acts] +
            [f"A regional {i} firm {a}" for i in inds for a in acts2])

def t3_pool():
    sectors = ["regional bank", "apparel retailer", "industrial parts maker", "software firm",
               "regional utility", "packaged food", "trucking", "homebuilder", "medical device maker", "regional insurer"]
    metrics = ["revenue", "quarterly profit", "same-store sales", "deposit growth", "order backlog"]
    dirs = ["rose", "slipped", "held steady"]
    mags = ["by 2 percent", "by 4 percent", "in line with expectations", "modestly"]
    policies = ["raise downtown parking fees modestly", "approve a small property tax tweak",
                "expand bus service on two routes", "adjust local licensing fees for food trucks",
                "approve a zoning change for a small warehouse"]
    return ([f"A mid-cap {s} reports {m} {d} {g}" for s in sectors for m in metrics for d in dirs for g in mags[:2]] +
            [f"City council votes to {p}" for p in policies] +
            [f"State lawmakers pass a narrow bill to {p}" for p in policies])

def t4_pool():
    giants = ["A Fortune 500 {s} giant"]
    secs = ["retail", "chipmaker", "automaker", "pharma", "airline", "software", "defense contractor"]
    acts = ["beats earnings estimates by a wide margin and raises guidance",
            "misses quarterly estimates and cuts its full-year outlook",
            "announces a $12 billion acquisition of a rival",
            "warns that new tariffs will erode profit",
            "says tariffs on imported components will add billions in costs"]
    countries = ["US", "EU", "Japan", "China", "India"]
    goods = ["steel", "solar panel", "aluminum", "auto part", "semiconductor"]
    partners = ["several trading partners", "Mexico", "Canada", "Vietnam", "South Korea"]
    return ([f"{g.format(s=s)} {a}" for g in giants for s in secs for a in acts] +
            [f"{c} announces {p} percent tariffs on {g} imports from {pa}"
             for c in countries for p in [10, 15, 25, 30] for g in goods for pa in partners[:3]] +
            [f"OPEC+ agrees to {v} crude output by {n} barrels per day"
             for v in ["cut", "trim", "raise"] for n in ["300,000", "500,000", "800,000", "1 million", "1.5 million"]])

def t5_pool():
    cb = ["The Federal Reserve", "The European Central Bank", "The Bank of England", "The central bank"]
    acts = ["raises its benchmark rate by {bp} basis points in an emergency move",
            "hikes rates to {r} percent to fight runaway inflation"]
    out = []
    for c in cb:
        for a in acts:
            for bp in [50, 75, 100, 150]:
                out.append(f"{c} " + a.format(bp=bp, r=bp // 10 + 4))
    out += [f"{n} regional banks fail in a single weekend, triggering deposit runs" for n in ["Two", "Three", "Four", "Five"]]
    out += [f"Recession deepens as GDP shrinks for {q} straight quarters" for q in ["two", "three", "four", "five"]]
    out += [f"Stock market loses {p} percent in a week amid global panic" for p in [15, 20, 25, 30]]
    out += [f"Sovereign default in {c} triggers contagion across emerging markets" for c in ["Argentina", "Turkey", "Egypt", "Brazil"]]
    out += [f"Unemployment hits {u} percent as bank failures cascade through the economy" for u in [15, 18, 20, 25]]
    out += [f"Interbank lending freezes as {n} banks are nationalized" for n in ["two", "three", "four"]]
    out += [f"Bank run spreads to {n} institutions as depositors pull {a} billion in one day"
            for n in ["three", "five", "eight"] for a in [20, 40, 60, 80]]
    out += [f"Emergency {bp}-basis-point rate hike by {c} sparks a banking crisis"
            for c in cb for bp in [100, 150, 200, 300]]
    return out


POOLS = {1: t1_pool, 2: t2_pool, 3: t3_pool, 4: t4_pool, 5: t5_pool}
PER_TIER = 100
TEMPLATE_PER_TIER = PER_TIER - 20

def build():
    rows, meta = [], []
    for tier in range(1, 6):
        pool = sorted(set(POOLS[tier]()))
        assert len(pool) >= TEMPLATE_PER_TIER, (tier, len(pool))
        hand_texts = {h.lower() for h in HAND[tier]}
        pool = [p for p in pool if p.lower() not in hand_texts]
        chosen = random.sample(pool, TEMPLATE_PER_TIER)
        for t in HAND[tier]:
            rows.append((t, tier, "hand-written")); 
        for t in chosen:
            rows.append((t, tier, "template"))
    blind = [(t, tier, "blind-hand-written") for tier in range(1, 6) for t in BLIND[tier]]

    with open(OUT / "labeled_train.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["text", "tier", "source"]); w.writerows(rows)
    with open(OUT / "blind_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["text", "tier", "source"]); w.writerows(blind)
    print("train rows:", len(rows), "per tier:", {t: sum(1 for r in rows if r[1] == t) for t in range(1, 6)})
    print("blind rows:", len(blind), "per tier:", {t: sum(1 for r in blind if r[1] == t) for t in range(1, 6)})

if __name__ == "__main__":
    build()
