"""Shared analysis code for the Streamlit app (same methods as the project notebook)."""
import itertools
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, confusion_matrix, f1_score,
                             normalized_mutual_info_score)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/mehreengillani/data620-FinalProject"
RAW = "https://raw.githubusercontent.com/mehreengillani/data620-FinalProject/main"
LINKS = {
    "dataset": f"{REPO}/blob/main/AiEngineCitationDataset.csv",
    "prompts": f"{REPO}/blob/main/prompts.py",
    "notebook": f"{REPO}/blob/main/DATA620_FinalProject_AI_Search_Citations.ipynb",
    "repo": REPO,
}

ENGINES = ["perplexity", "claude", "openai"]
NAME = {"perplexity": "Perplexity", "claude": "Claude", "openai": "OpenAI"}
COLORS = {"perplexity": "#257DE0", "claude": "#F47230", "openai": "#00A884"}
TOPIC_EXCLUDE = {"Query Robustness", "Brand Comparison", "Controversial / Debated"}

# ---------------------------------------------------------------- loading

def load_raw():
    """Dataset and prompt metadata, from the app folder or straight from GitHub."""
    local = HERE / "AiEngineCitationDataset.csv"
    df = pd.read_csv(local if local.exists() else f"{RAW}/AiEngineCitationDataset.csv")
    import sys
    sys.path.insert(0, str(HERE))
    try:
        from prompts import PROMPT_METADATA
    except ImportError:  # prompts.py not next to the app: fetch it
        import urllib.request
        code = urllib.request.urlopen(f"{RAW}/prompts.py").read().decode()
        ns = {}
        exec(code, ns)
        PROMPT_METADATA = ns["PROMPT_METADATA"]
    meta = pd.DataFrame(PROMPT_METADATA)
    return df.merge(meta, on="prompt", how="left"), meta


def to_domain(u):
    d = urlparse(u).netloc.lower()
    return d[4:] if d.startswith("www.") else d


MEDIA = {"forbes.com", "nytimes.com", "cnn.com", "cnbc.com", "fortune.com", "businessinsider.com", "usatoday.com",
         "bbc.com", "theguardian.com", "washingtonpost.com", "npr.org", "reuters.com", "apnews.com", "time.com",
         "business.com", "nbcnews.com"}
REVIEW = {"rtings.com", "tomsguide.com", "pcmag.com", "uk.pcmag.com", "techradar.com", "cnet.com", "wired.com",
          "zdnet.com", "nerdwallet.com", "investopedia.com", "bankrate.com", "goodhousekeeping.com",
          "consumerreports.org", "pcworld.com", "technologyadvice.com", "g2.com", "capterra.com", "theverge.com",
          "engadget.com", "laptopmag.com", "nymag.com"}
HEALTH = {"mayoclinic.org", "health.clevelandclinic.org", "my.clevelandclinic.org", "clevelandclinic.org",
          "healthline.com", "webmd.com", "medicalnewstoday.com", "heart.org", "hopkinsmedicine.org",
          "verywellhealth.com", "verywellfit.com"}
TYPE_ORDER = ["Government", "Academic", "Health institution", "News & media", "Review & advice",
              "Brands, blogs & other"]
TYPE_COLORS = dict(zip(TYPE_ORDER, ["#1B2433", "#6A4CE2", "#008A17", "#C2410C", "#0E7490", "#B8C2CE"]))


def source_type(d):
    if d.endswith(".gov") or ".gov." in d:
        return "Government"
    if d.endswith(".edu") or ".edu." in d:
        return "Academic"
    if d in HEALTH:
        return "Health institution"
    if d in MEDIA:
        return "News & media"
    if d in REVIEW:
        return "Review & advice"
    return "Brands, blogs & other"


def clean(t):
    t = re.sub(r"\\[a-zA-Z]+", " ", t)
    t = re.sub(r"\]\([^)]*\)", "]", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"\b[\w.-]+\.(com|org|gov|edu|net|io|co|uk)\b\S*", " ", t)
    t = re.sub(r"utm_source=\w+", " ", t)
    t = re.sub(r"\[\d+\]", " ", t)
    t = re.sub(r"[#*_`>|{}\\^$]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan


def syllables(w):
    groups = re.findall(r"[aeiouy]+", w.lower())
    return max(1, len(groups) - (1 if w.lower().endswith("e") and len(groups) > 1 else 0))


# ---------------------------------------------------------------- core tables

def build_core():
    df, meta = load_raw()
    cit = df[df.source_type == "citation"].copy()
    cit["domain"] = cit.url.map(to_domain)
    cit["stype"] = cit.domain.map(source_type)
    ret = df[df.source_type == "retrieval"].copy()
    ret["domain"] = ret.url.map(to_domain)
    ans = df[df.source_type == "answer"].reset_index(drop=True)
    ans["clean"] = ans.text.map(clean)

    tokens = ans.clean.str.lower().str.findall(r"[a-z]+(?:'[a-z]+)?")
    sents = ans.clean.str.split(r"(?<=[.!?])\s+")
    ans["words"] = tokens.str.len()
    ans["words_per_sentence"] = ans.words / sents.str.len()
    ans["reading_ease"] = [206.835 - 1.015 * (len(t) / max(1, len(s))) - 84.6 * (sum(map(syllables, t)) / max(1, len(t)))
                           for t, s in zip(tokens, sents)]
    ans["bullets"] = ans.text.str.count(r"\n\s*(?:[-*•]|\d+\.)\s")
    ans["headings"] = ans.text.str.count(r"\n#+\s|\*\*[^*\n]+\*\*")
    ans["numbers"] = ans.clean.str.count(r"\b\d[\d,.%]*\b")
    ans["debated"] = np.where(ans.category == "Controversial / Debated", "Debated questions", "Other questions")
    return {"df": df, "meta": meta, "cit": cit, "ret": ret, "ans": ans}


def add_tone(ans):
    """VADER sentiment and the authority score."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    ans = ans.copy()
    ans["sentiment"] = [np.mean([vader.polarity_scores(s)["compound"] for s in re.split(r"(?<=[.!?])\s+", t)
                                 if len(s) > 3] or [0]) for t in ans.clean]
    low = ans.clean.str.lower()
    verdicts = r"(bottom line|best overall|my (?:top )?(?:pick|recommendation)|i(?:'d| would)? recommend|our pick|top pick|the winner|go with)"
    certainty = (r"\b(definitely|certainly|clearly|always|never|must|proven|guaranteed|essential|crucial|undoubtedly|"
                 r"absolutely|the key is|you need to|you should|the most important)\b")
    directive = re.compile(r"\s*(?:[-*•]|\d+\.)?\s*\**\s*(use|try|choose|start|avoid|pick|go|set|keep|add|eat|drink|get|"
                           r"make|check|compare|look|stick|limit|aim|focus|buy|skip|don't|do not|consider)\b")
    ans["verdicts"] = 100 * low.str.count(verdicts) / ans.words
    ans["certainty"] = 100 * low.str.count(certainty) / ans.words
    ans["specifics"] = 100 * ans.numbers / ans.words
    ans["directives"] = [np.mean([bool(directive.match(s)) for s in ss if len(s.strip()) > 10] or [0])
                         for ss in ans.text.str.lower().str.split(r"(?<=[.!?])\s+|\n+")]
    sig = ["verdicts", "directives", "certainty", "specifics"]
    z = (ans[sig] - ans[sig].mean()) / ans[sig].std()
    ans["authority"] = z.mean(axis=1)
    cuts = ans.authority.quantile([1 / 3, 2 / 3]).values
    ans["tone"] = pd.cut(ans.authority, [-np.inf, cuts[0], cuts[1], np.inf], labels=["Neutral", "Moderate", "Authoritative"])
    return ans


# ---------------------------------------------------------------- networks

def build_networks(cit, meta):
    cat = meta.set_index("prompt").category
    B = nx.Graph()
    for (p, d), w in cit.groupby(["prompt", "domain"]).size().items():
        B.add_node(p, kind="prompt", category=cat[p])
        B.add_node(d, kind="domain", stype=source_type(d))
        B.add_edge(p, d, weight=int(w))
    prompts = [n for n, k in B.nodes(data="kind") if k == "prompt"]
    domains = [n for n, k in B.nodes(data="kind") if k == "domain"]
    D = nx.bipartite.weighted_projected_graph(B, domains)
    P = nx.bipartite.weighted_projected_graph(B, prompts)
    for u, v, w in D.edges(data="weight"):
        D[u][v]["dist"] = 1 / w
    return B, D, P, prompts, domains


def centrality_table(D, cit):
    G = D.subgraph(max(nx.connected_components(D), key=len)).copy()
    n_eng = cit.groupby("domain").engine.nunique()
    n_prompts = cit.groupby("domain").prompt.nunique()
    t = pd.DataFrame({
        "Degree": nx.degree_centrality(G),
        "Eigenvector": nx.eigenvector_centrality(G, weight="weight", max_iter=2000),
        "PageRank": nx.pagerank(G, weight="weight"),
        "Betweenness": nx.betweenness_centrality(G, weight="dist", k=500, seed=42),
        "Closeness": nx.closeness_centrality(G, distance="dist"),
    })
    t["Source type"] = t.index.map(source_type)
    t["Engines citing"] = t.index.map(n_eng)
    t["Prompts citing"] = t.index.map(n_prompts)
    return t.sort_values("PageRank", ascending=False)


def communities(P, meta, resolution=1.0, algorithm="Louvain"):
    cat = meta.set_index("prompt").category
    if algorithm == "Louvain":
        comms = nx.community.louvain_communities(P, weight="weight", resolution=resolution, seed=42)
    elif algorithm == "Greedy modularity":
        comms = list(nx.community.greedy_modularity_communities(P, weight="weight", resolution=resolution))
    else:
        comms = list(nx.community.asyn_lpa_communities(P, weight="weight", seed=42))
    comms = sorted(comms, key=len, reverse=True)
    lab = pd.Series({p: i for i, c in enumerate(comms) for p in c})
    topical = [p for p in P if cat[p] not in TOPIC_EXCLUDE]
    return {
        "comms": comms, "labels": lab,
        "modularity": nx.community.modularity(P, comms, weight="weight"),
        "ari": adjusted_rand_score(cat[topical], lab[topical]),
        "nmi": normalized_mutual_info_score(cat[topical], lab[topical]),
    }


def islands(D, level, min_size=3):
    H = nx.Graph([(u, v, d) for u, v, d in D.edges(data=True) if d["weight"] > level])
    return sorted([c for c in nx.connected_components(H) if len(c) >= min_size], key=len, reverse=True)


# ---------------------------------------------------------------- text

STOP = set(ENGLISH_STOP_WORDS) | {
    "ll", "don", "ve", "re", "s", "t", "e", "g", "eg", "ie", "etc", "use", "using", "like", "make", "best", "good",
    "great", "way", "ways", "also", "just", "can", "may", "want", "need", "help", "based", "choose", "option",
    "options", "specific", "especially", "include", "includes", "including", "overall", "generally", "usually",
    "typically", "example", "often", "key", "important", "consider", "strong", "simple", "better", "right", "really",
    "lot", "things", "thing", "new", "time"}


def content_tokens(t):
    return [w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2]


def collocations(texts, n=12, min_count=40):
    uni, bi = Counter(), Counter()
    for t in texts:
        toks = content_tokens(t)
        uni.update(toks)
        bi.update(zip(toks, toks[1:]))
    N = sum(uni.values())
    scores = {(a, b): math.log2(c * N / (uni[a] * uni[b])) for (a, b), c in bi.items() if c >= min_count}
    top = sorted(scores.items(), key=lambda x: -x[1])[:n]
    return pd.DataFrame([{"Word pair": f"{a} {b}", "Count": bi[(a, b)], "PMI": round(s, 2)} for (a, b), s in top]
                        ).sort_values("Count", ascending=False)


def topic_model(ans, k=10):
    vec = TfidfVectorizer(stop_words=list(STOP), min_df=5, max_df=0.5, token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(ans.clean.str.lower())
    nmf = NMF(n_components=k, random_state=42, init="nndsvda", max_iter=500)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    words = [", ".join(terms[np.argsort(c)[::-1][:7]]) for c in nmf.components_]
    topic = W.argmax(1)
    mt = ~ans.category.isin(TOPIC_EXCLUDE)
    return {"topic": topic, "words": words,
            "ari": adjusted_rand_score(ans.category[mt], topic[mt.values]),
            "nmi": normalized_mutual_info_score(ans.category[mt], topic[mt.values])}


def similarity_matrix(ans):
    from sklearn.metrics.pairwise import cosine_similarity
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.8).fit_transform(ans.clean)
    return X, cosine_similarity(X)


def answer_pairs(ans, cit, S):
    dom_by_run = cit.groupby(["prompt", "engine", "run"]).domain.apply(set).to_dict()
    rows = []
    for p, idx in ans.groupby("prompt").groups.items():
        for i, j in itertools.combinations(idx, 2):
            ki, kj = (p, ans.engine[i], ans.run[i]), (p, ans.engine[j], ans.run[j])
            if ki in dom_by_run and kj in dom_by_run:
                a, b = sorted([ans.engine[i], ans.engine[j]], key=ENGINES.index)
                rows.append({"prompt": p, "pair": f"{NAME[a]} vs {NAME[b]}", "same_engine": a == b,
                             "cit_jaccard": jaccard(dom_by_run[ki], dom_by_run[kj]), "text_cos": S[i, j]})
    return pd.DataFrame(rows), dom_by_run


def fixed_effects(cp):
    import statsmodels.formula.api as smf
    m = smf.ols("text_cos ~ cit_jaccard + C(pair) + C(prompt)", data=cp).fit(
        cov_type="cluster", cov_kwds={"groups": cp.prompt.astype("category").cat.codes})
    lo, hi = m.conf_int().loc["cit_jaccard"]
    return m.params["cit_jaccard"], lo, hi


def mantel(ans, cit, X, meta, n_perm=999):
    cat = meta.set_index("prompt").category
    plist = sorted(p for p in cit.prompt.unique() if cat[p] not in TOPIC_EXCLUDE)
    from sklearn.metrics.pairwise import cosine_similarity
    ps = {p: set(cit[cit.prompt == p].domain) for p in plist}
    Mc = np.array([[jaccard(ps[a], ps[b]) for b in plist] for a in plist])
    cv = np.vstack([np.asarray(X[(ans.prompt == p).values].mean(axis=0)).ravel() for p in plist])
    Mt = cosine_similarity(cv)
    iu = np.triu_indices(len(plist), 1)
    r = spearmanr(Mc[iu], Mt[iu]).statistic
    rng = np.random.default_rng(42)
    perm = [spearmanr(Mc[iu], Mt[o][:, o][iu]).statistic for o in (rng.permutation(len(plist)) for _ in range(n_perm))]
    p = (1 + np.sum(np.array(perm) >= r)) / (n_perm + 1)
    same = np.array([[cat[a] == cat[b] for b in plist] for a in plist])
    return {"r": r, "p": p, "pairs": pd.DataFrame({"citation": Mc[iu], "text": Mt[iu], "same": same[iu]})}


# ---------------------------------------------------------------- prediction

def engine_classifier(ans):
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    model = make_pipeline(vec, LinearSVC(C=1))
    pred = cross_val_predict(model, ans.clean, ans.engine, groups=ans.prompt, cv=GroupKFold(5))
    style = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    feats = ans[["words", "words_per_sentence", "reading_ease", "bullets", "headings", "numbers"]]
    pred_s = cross_val_predict(style, feats, ans.engine, groups=ans.prompt, cv=GroupKFold(5))
    lr = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)),
                       LogisticRegression(max_iter=3000, C=10)).fit(ans.clean, ans.engine)
    v, clf = lr.steps[0][1], lr.steps[1][1]
    fn = np.array(v.get_feature_names_out())
    words = {e: list(fn[np.argsort(clf.coef_[list(clf.classes_).index(e)])[::-1][:15]]) for e in ENGINES}
    return {"cm": confusion_matrix(ans.engine, pred, labels=ENGINES),
            "f1": f1_score(ans.engine, pred, average="macro"),
            "f1_style": f1_score(ans.engine, pred_s, average="macro"),
            "words": words}


def feature_comparison(ans, cit, D):
    cent = centrality_table(D, cit)
    n_eng = cit.groupby("domain").engine.nunique()
    dom_by_run = cit.groupby(["prompt", "engine", "run"]).domain.apply(set).to_dict()
    mask = np.array([(p, e, r) in dom_by_run for p, e, r in zip(ans.prompt, ans.engine, ans.run)])
    A = ans[mask].reset_index(drop=True)
    docs = [" ".join(sorted(dom_by_run[(p, e, r)])) for p, e, r in zip(A.prompt, A.engine, A.run)]
    rows = []
    for p, e, r in zip(A.prompt, A.engine, A.run):
        ds = list(dom_by_run[(p, e, r)])
        st = Counter(source_type(d) for d in ds)
        f = {f"share_{t}": st[t] / len(ds) for t in TYPE_ORDER}
        f.update({"n": len(ds), "pr": np.mean([cent.PageRank.get(d, 0) for d in ds]),
                  "bt": np.mean([cent.Betweenness.get(d, 0) for d in ds]),
                  "ne": np.mean([n_eng[d] for d in ds])})
        rows.append(f)
    NF = pd.DataFrame(rows)
    Xd = normalize(TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=2).fit_transform(docs))
    Xn = normalize(csr_matrix(StandardScaler().fit_transform(NF.values)))
    Xw = normalize(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)).fit_transform(A.clean))
    Xnet = normalize(hstack([Xd, Xn]).tocsr())
    sets = {"Text only": Xw, "Network only": Xnet, "Text + network": hstack([Xw, Xnet]).tocsr()}
    out = []
    for target, m in [("Engine", np.ones(len(A), bool)), ("Topic", (~A.category.isin(TOPIC_EXCLUDE)).values)]:
        y = A[target.lower() if target == "Engine" else "category"].to_numpy(dtype=object)[m]
        for name, X in sets.items():
            pr = cross_val_predict(LogisticRegression(max_iter=4000, C=10), X[m], y, groups=A.prompt.to_numpy(dtype=object)[m],
                                   cv=GroupKFold(5))
            out.append({"Target": target, "Features": name, "Macro-F1": f1_score(y, pr, average="macro")})
    return pd.DataFrame(out)
