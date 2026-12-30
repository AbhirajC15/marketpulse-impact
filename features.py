"""Feature extractor shared by training and the web service.

Three feature families, stacked into one sparse matrix:
  1. word TF-IDF (1-2 grams)            - lexical signal
  2. character TF-IDF (char_wb 3-5)     - robust to spelling / punctuation
  3. domain features (dense, scaled):
       finance / macro / scale keyword counts (normalised by length),
       number features (percent mentions, log10 of the largest $ or
       billion/million/trillion figure), and entity-style cues
       (Fortune 500, central bank, OPEC, Federal Reserve, city/county...).
"""
import math
import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

FINANCE = ["stock", "shares", "earnings", "revenue", "profit", "quarterly", "estimates", "guidance",
           "dividend", "bond", "yield", "bank", "lending", "deposit", "market", "index", "investors",
           "trading", "merger", "acquisition", "ipo", "bankruptcy", "credit", "loan", "margin",
           "tariff", "tariffs", "oil", "barrels", "crude", "currency", "outlook", "forecast", "shares"]
MACRO = ["federal reserve", "central bank", "rate hike", "rates", "basis points", "recession", "gdp",
         "unemployment", "inflation", "depression", "crisis", "contagion", "systemic", "default",
         "panic", "liquidity", "bailout", "nationalized", "collapse", "crash", "deflation", "emergency",
         "run on deposits", "bank failures", "sovereign", "opec", "trade war", "contraction"]
SCALE = ["billion", "trillion", "million", "global", "nationwide", "national", "worldwide", "fortune 500",
         "megacap", "mid-cap", "mid-size", "midsize", "regional", "local", "county", "city", "town",
         "neighborhood", "viral", "views", "upvotes", "streaming", "boutique", "family-owned", "small",
         "startup", "major", "largest", "entire", "every", "several", "all"]
ENTITY_CUES = ["federal reserve", "european central bank", "bank of england", "opec", "opec+",
               "fortune 500", "s&p", "nasdaq", "dow", "congress", "white house", "washington",
               "china", "eu", "european union", "treasury", "imf", "world bank"]

NUM_RE = re.compile(r"(\$?\d[\d,]*(?:\.\d+)?)\s*(billion|million|trillion|k|b|m|bn)?", re.I)
MULT = {"billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "million": 1e6, "m": 1e6, "k": 1e3}


def _count(text, terms):
    return sum(len(re.findall(r"\b" + re.escape(t) + r"\b", text)) for t in terms)


def domain_vector(text):
    t = text.lower()
    n_words = max(1, len(t.split()))
    f_cnt = _count(t, FINANCE)
    m_cnt = _count(t, MACRO)
    s_cnt = _count(t, SCALE)
    e_cnt = _count(t, ENTITY_CUES)
    pct = len(re.findall(r"\d\s*(?:%|percent)", t))
    maxmag = 0.0
    nums = 0
    for m in NUM_RE.finditer(t):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            v = float(raw.replace("$", "").replace(",", ""))
        except ValueError:
            continue
        nums += 1
        v *= MULT.get(unit, 1.0)
        maxmag = max(maxmag, v)
    log_mag = math.log10(maxmag + 1.0) / 12.0  # ~0..1 for values up to 1e12
    has_money = 1.0 if re.search(r"\$|billion|million|trillion|percent|%", t) else 0.0
    return [
        f_cnt / n_words, m_cnt / n_words, s_cnt / n_words, e_cnt / n_words,
        min(f_cnt, 5) / 5, min(m_cnt, 5) / 5, min(s_cnt, 5) / 5, min(e_cnt, 3) / 3,
        min(pct, 3) / 3, min(nums, 5) / 5, log_mag, has_money,
        min(n_words, 60) / 60,
    ]


class MarketPulseFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, word_max_features=6000, char_max_features=8000, domain_weight=1.0):
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.domain_weight = domain_weight

    def fit(self, X, y=None):
        X = list(X)
        self.word_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                     max_features=self.word_max_features, lowercase=True)
        self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                     min_df=2, max_features=self.char_max_features, lowercase=True)
        self.word_.fit(X)
        self.char_.fit(X)
        return self

    def transform(self, X):
        X = list(X)
        dom = np.array([domain_vector(x) for x in X], dtype=float) * self.domain_weight
        return sparse.hstack([self.word_.transform(X), self.char_.transform(X),
                              sparse.csr_matrix(dom)]).tocsr()

    def get_feature_names(self):
        names = list(self.word_.get_feature_names_out()) + list(self.char_.get_feature_names_out())
        names += ["kw:finance/len", "kw:macro/len", "kw:scale/len", "kw:entity/len",
                  "kw:finance_n", "kw:macro_n", "kw:scale_n", "kw:entity_n",
                  "num:percent", "num:count", "num:log_magnitude", "num:has_money", "len:words"]
        return names


# Tier geometry: each tier owns a 20-point band; tier centre is the band midpoint.
TIER_NAMES = {1: "Low Impact", 2: "Moderately Low", 3: "Medium", 4: "Moderately High", 5: "High"}
TIER_BANDS = {1: (1, 20), 2: (21, 40), 3: (41, 60), 4: (61, 80), 5: (81, 100)}
TIER_CENTRES = np.array([10.5, 30.5, 50.5, 70.5, 90.5])


def score_from_probs(probs):
    """Smooth 1-100 score: expected value of tier centres under the model's class probabilities."""
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    s = float(np.dot(p, TIER_CENTRES))
    return max(1.0, min(100.0, s))


def tier_from_score(score):
    """Tier label follows the score band so the number and the label always agree."""
    s = int(round(score))
    for tier, (lo, hi) in TIER_BANDS.items():
        if lo <= s <= hi:
            return tier
    return 1 if s < 1 else 5
