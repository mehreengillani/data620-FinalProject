"""Where AI search engines get their answers: interactive companion to the DATA 620 final project."""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import analysis as A

st.set_page_config(page_title="Citation Networks and Answer Text of AI Search Engines | Mehreen Ali Gillani", page_icon=":material/hub:",
                   layout="wide", initial_sidebar_state="expanded")

INK, SLATE, RULE, MIST = "#1B2433", "#5E6B7D", "#DDE3EA", "#F3F5F8"
E, N, C = A.ENGINES, A.NAME, A.COLORS
TEXT = {"perplexity": "#1F6FCB", "claude": "#D4561A", "openai": "#00866A"}   # deeper shades of the chart colors, readable as text

import re as _re
_ENGINE_RE = _re.compile(r"(?<![\w-])(Perplexity|Claude|OpenAI)(?![\w-])")


def ink(html):
    """Color every engine name in a piece of HTML text with that engine's color."""
    parts = _re.split(r"(<[^>]+>)", html)          # never touch text inside tags
    return "".join(p if p.startswith("<") else _ENGINE_RE.sub(
        lambda m: f'<span class="eng e-{m.group(1).lower()}">{m.group(1)}</span>', p) for p in parts)


_st_markdown = st.markdown


def _markdown(body, unsafe_allow_html=False, **kw):
    if unsafe_allow_html and "<style>" not in body:
        body = ink(body)
    return _st_markdown(body, unsafe_allow_html=unsafe_allow_html, **kw)


st.markdown = _markdown

# ---------------------------------------------------------------- look and feel
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button, .stSelectbox, .stRadio {{
  font-family: 'Archivo', system-ui, sans-serif; font-stretch: 100%; }}
h1, h2, h3, h4 {{ font-family: 'Archivo', system-ui, sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-stretch: 118%; font-weight: 750 !important; font-size: 2.6rem !important; line-height: 1.08 !important; }}
h2 {{ font-stretch: 112%; font-weight: 700 !important; font-size: 1.55rem !important; margin-top: 1.4rem !important; }}
h3 {{ font-stretch: 106%; font-weight: 650 !important; font-size: 1.15rem !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
p, li {{ color: {INK}; line-height: 1.55; }}
.eng {{ font-weight: 650; }}
.e-perplexity {{ color: {TEXT["perplexity"]}; }} .e-claude {{ color: {TEXT["claude"]}; }} .e-openai {{ color: {TEXT["openai"]}; }}
h1 .eng {{ font-weight: 750; }}
.cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.1rem; margin: .4rem 0 .6rem 0; }}
@media (max-width: 900px) {{ .cards {{ grid-template-columns: 1fr; }} }}
.card {{ border: 1px solid {RULE}; border-top: 6px solid var(--c); border-radius: 4px 4px 10px 10px; padding: 1rem 1.1rem .8rem 1.1rem;
         background: linear-gradient(180deg, var(--t) 0, #FFFFFF 5.5rem); }}
.card .name {{ font-stretch: 120%; font-weight: 800; font-size: 1.6rem; color: var(--c); line-height: 1.1; }}
.card .persona {{ font-size: 1rem; color: {INK}; margin: .2rem 0 .8rem 0; font-weight: 550; }}
.card .stat {{ display: flex; align-items: baseline; gap: .7rem; padding: .42rem 0; border-top: 1px solid {RULE}; }}
.card .stat b {{ font-stretch: 112%; font-size: 1.35rem; color: var(--c); min-width: 4.6rem; font-weight: 750; }}
.card .stat span {{ font-size: .9rem; color: {SLATE}; line-height: 1.3; }}
.project {{ font-stretch: 108%; font-weight: 650; font-size: 1.02rem; color: {SLATE}; margin-bottom: .5rem; }}
.byline {{ border-top: 1px solid {RULE}; padding-top: .7rem; margin: 0 0 1.1rem 0; max-width: 46rem; font-size: .98rem; color: {INK}; }}
.byline span {{ color: {SLATE}; }}
.lead {{ font-size: 1.18rem; color: {SLATE}; max-width: 46rem; line-height: 1.5; margin: .4rem 0 1.2rem 0; }}
.note {{ color: {SLATE}; font-size: .92rem; max-width: 52rem; }}
.engine-head {{ border-top: 4px solid var(--c); padding-top: .55rem; margin-bottom: .35rem; }}
.engine-head b {{ font-stretch: 112%; font-size: 1.05rem; }}
.engine-head .count {{ color: {SLATE}; font-size: .9rem; margin-left: .4rem; font-weight: 400; }}
.dom {{ display: flex; justify-content: space-between; gap: .6rem; padding: .28rem 0; border-bottom: 1px solid {RULE};
        font-size: .93rem; }}
.dom.shared {{ font-weight: 650; }}
.dom small {{ color: {SLATE}; font-weight: 400; white-space: nowrap; }}
.dot {{ display: inline-block; width: .62rem; height: .62rem; border-radius: 50%; margin-right: .18rem;
        vertical-align: baseline; }}
.finding {{ border-left: 3px solid {INK}; padding: .1rem 0 .1rem .9rem; margin: .9rem 0; max-width: 50rem; }}
.finding b {{ font-stretch: 108%; }}
.takeaway {{ background: {MIST}; border-radius: 6px; padding: .85rem 1.05rem; margin: .4rem 0 1rem 0; max-width: 60rem; }}
.takeaway p, .takeaway li {{ margin: .15rem 0; font-size: .96rem; }}
[data-testid="stMetricValue"] {{ font-stretch: 112%; font-weight: 700; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ color: {SLATE}; }}
[data-testid="stSidebar"] {{ background: {MIST}; border-right: 1px solid {RULE}; }}
.sidebar-title {{ font-stretch: 115%; font-weight: 750; font-size: 1.12rem; line-height: 1.2; color: {INK}; }}
.legend {{ display: flex; gap: .9rem; flex-wrap: wrap; font-size: .88rem; margin-top: .6rem; color: {INK}; }}
.sidebar-sub {{ color: {SLATE}; font-size: .86rem; margin-top: .25rem; }}
a {{ color: {INK} !important; text-decoration-color: #9AA6B5 !important; }}
:focus-visible {{ outline: 2px solid {INK} !important; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
""", unsafe_allow_html=True)

pio.templates["report"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Archivo, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif", color=INK, size=13),
    paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(gridcolor="#EEF1F5", zerolinecolor=RULE, linecolor=RULE, ticks=""),
    yaxis=dict(gridcolor="#EEF1F5", zerolinecolor=RULE, linecolor=RULE, ticks=""),
    margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(font_family="Archivo, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
    title=dict(font=dict(size=15), x=0, xanchor="left")))
pio.templates.default = "report"
ENGINE_MAP = {N[e]: C[e] for e in E}


def dot(e):
    return f'<span class="dot" style="background:{C[e]}"></span>'


def takeaway(*lines):
    st.markdown('<div class="takeaway">' + "".join(f"<p>{l}</p>" for l in lines) + "</div>", unsafe_allow_html=True)


def chart(fig, height=None):
    if height:
        fig.update_layout(height=height)
    has_title = bool(fig.layout.title.text)
    fig.update_layout(legend_title_text="", margin_t=78 if has_title else 30,
                      title=dict(y=0.985, yanchor="top"), legend=dict(y=1.0, yanchor="bottom", x=0))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


# ---------------------------------------------------------------- cached data
@st.cache_data(show_spinner="Loading the dataset")
def core():
    return A.build_core()


@st.cache_data(show_spinner="Scoring tone and style")
def tone():
    return A.add_tone(core()["ans"])


@st.cache_resource(show_spinner="Building the citation networks")
def networks():
    d = core()
    return A.build_networks(d["cit"], d["meta"])


@st.cache_data(show_spinner="Computing centrality")
def centrality():
    return A.centrality_table(networks()[1], core()["cit"])


@st.cache_data(show_spinner="Comparing answer texts")
def similarity():
    d = core()
    X, S = A.similarity_matrix(d["ans"])
    pairs, _ = A.answer_pairs(d["ans"], d["cit"], S)
    return X, S, pairs


@st.cache_data(show_spinner="Running the regression and the Mantel test")
def combined_stats():
    d = core()
    X, S, pairs = similarity()
    b, lo, hi = A.fixed_effects(pairs)
    m = A.mantel(d["ans"], d["cit"], X, d["meta"])
    return b, lo, hi, m


@st.cache_data(show_spinner="Training the engine classifier with cross-validation")
def classifier():
    return A.engine_classifier(core()["ans"])


@st.cache_data(show_spinner="Comparing text, network and combined features")
def feature_comp():
    d = core()
    return A.feature_comparison(d["ans"], d["cit"], networks()[1])


@st.cache_data(show_spinner="Fitting the topic model")
def topics(k):
    return A.topic_model(core()["ans"], k)


# ---------------------------------------------------------------- pages

def page_overview():
    d = core()
    cit, ans, meta = d["cit"], d["ans"], d["meta"]
    st.markdown('<div class="project">DATA 620 Final Project: Citation Networks and Answer Text of AI Search Engines</div>',
                unsafe_allow_html=True)
    st.markdown("<h1>Ask Perplexity, Claude and OpenAI the same question, and they cite almost entirely different websites</h1>",
                unsafe_allow_html=True)
    st.markdown('<p class="lead">115 everyday questions were sent five times each to Perplexity, Claude and OpenAI. '
                'This site explores where their answers come from, using network analysis of 6,402 citations '
                'and text processing of 1,725 answers.</p>', unsafe_allow_html=True)
    st.markdown('<div class="byline"><b>Mehreen Ali Gillani</b><br><span>Instructor: Professor Alain Ledon</span></div>',
                unsafe_allow_html=True)
    c1, c2, c3, _ = st.columns([1, 1, 1, 2.2])
    c1.link_button("Dataset (CSV)", A.LINKS["dataset"], use_container_width=True)
    c2.link_button("Prompt list", A.LINKS["prompts"], use_container_width=True)
    c3.link_button("Notebook", A.LINKS["notebook"], use_container_width=True)

    # ---- who cites what (three-circle diagram) next to the key facts
    st.markdown("## Who cites what")
    combo = cit.groupby("domain").engine.apply(lambda x: frozenset(x))
    cnt = combo.value_counts()
    get = lambda *es: int(cnt.get(frozenset(es), 0))
    left, right = st.columns([1.15, 1])
    with left:
        fig = go.Figure()
        centers = {"perplexity": (0, 0.62), "claude": (0.62, 0.62), "openai": (0.31, 0.08)}
        r = 0.5
        for e, (x, y) in centers.items():
            fig.add_shape(type="circle", x0=x - r, y0=y - r, x1=x + r, y1=y + r,
                          fillcolor=C[e], opacity=0.22, line=dict(color=C[e], width=3))
        labels = [((-0.2, 0.78), get("perplexity"), "only Perplexity"), ((0.82, 0.78), get("claude"), "only Claude"),
                  ((0.31, -0.22), get("openai"), "only OpenAI"), ((0.31, 0.86), get("perplexity", "claude"), ""),
                  ((0.05, 0.27), get("perplexity", "openai"), ""), ((0.57, 0.27), get("claude", "openai"), ""),
                  ((0.31, 0.44), get("perplexity", "claude", "openai"), "all three")]
        for (x, y), n, lab in labels:
            fig.add_annotation(x=x, y=y, text=f"<b>{n}</b>" + (f"<br><span style='font-size:11px'>{lab}</span>" if lab else ""),
                               showarrow=False, font=dict(size=19 if lab else 15, color=INK))
        for e, (x, y), (dx, dy) in zip(E, centers.values(), [(-0.38, 0.5), (0.38, 0.5), (0, -0.62)]):
            fig.add_annotation(x=x + dx, y=y + dy, text=f"<b>{N[e]}</b>", showarrow=False,
                               font=dict(size=16, color=TEXT[e]))
        fig.update_xaxes(visible=False, range=[-0.62, 1.24], scaleanchor="y")
        fig.update_yaxes(visible=False, range=[-0.62, 1.32])
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        total = int(cnt.sum())
        one = get("perplexity") + get("claude") + get("openai")
        all3 = (cit.domain.map(combo) == frozenset(E)).mean()
        st.markdown(f"""
<div class="finding"><b>{total:,} different websites</b> were cited across all 1,725 answers.</div>
<div class="finding"><b>{one / total:.0%} of them were cited by only one engine.</b> Each engine searches its own corner of the web.</div>
<div class="finding"><b>Only {get("perplexity", "claude", "openai")} websites are trusted by all three</b>, yet they collect {all3:.0%} of all citations:
a small shared core of review, health and news sites.</div>
<div class="finding"><b>Claude and OpenAI agree least</b>: just {get("claude", "openai") + get("perplexity", "claude", "openai")} websites in common.</div>
""", unsafe_allow_html=True)

    # ---- meet the engines
    st.markdown("## Meet the three engines")
    tn = tone()
    runs_cited = cit.groupby("engine")[["prompt", "run"]].apply(lambda g: len(g.drop_duplicates())) / 575
    stab = {}
    for e in E:
        v = []
        for p, g in cit[cit.engine == e].groupby("prompt"):
            sets = [set(x.domain) for _, x in g.groupby("run")]
            v += [A.jaccard(a_, b_) for a_, b_ in itertools.combinations(sets, 2)]
        stab[e] = np.mean(v)
    gov = cit.assign(g=cit.stype == "Government").groupby("engine").g.mean()
    brands = cit.assign(g=cit.stype == "Brands, blogs & other").groupby("engine").g.mean()
    auth = tn.groupby("engine").tone.apply(lambda x: (x == "Authoritative").mean())
    neutral = tn.groupby("engine").tone.apply(lambda x: (x == "Neutral").mean())
    words = ans.groupby("engine").words.median()
    sent = tn[tn.debated == "Other questions"].groupby("engine").sentiment.mean()
    tint = {"perplexity": "#EAF2FC", "claude": "#FDEEE6", "openai": "#E5F6F1"}
    cards = {
        "perplexity": ("The consistent researcher", [
            (f"{runs_cited['perplexity']:.0%}", "of runs come with citations"),
            (f"{stab['perplexity']:.0%}", "of sources repeat when you ask again, the most stable"),
            (f"{auth['perplexity']:.0%}", "of answers are authoritative: step-by-step instructions")]),
        "claude": ("The upbeat explainer", [
            (f"{runs_cited['claude']:.0%}", "of runs cite anything at all"),
            (f"{brands['claude']:.0%}", "of citations go to brands, blogs and company pages"),
            (f"{neutral['claude']:.0%}", "of answers stay neutral, with the most positive tone")]),
        "openai": ("The by-the-book advisor", [
            (f"{gov['openai']:.0%}", "of citations go to government sites"),
            (f"{words['openai']:.0f}", "words in a typical answer, the longest of the three"),
            ("0", "citations of forbes.com, the hub the other two rely on")]),
    }
    html = '<div class="cards">'
    for e in E:
        persona, stats = cards[e]
        html += (f'<div class="card" style="--c:{TEXT[e]};--t:{tint[e]}"><div class="name">{N[e]}</div>'
                 f'<div class="persona">{persona}</div>'
                 + "".join(f'<div class="stat"><b>{v}</b><span>{t}</span></div>' for v, t in stats) + "</div>")
    _st_markdown(html + "</div>", unsafe_allow_html=True)   # names here are already colored by the card style

    st.markdown("## Try it: one question, three engines")
    prompts = sorted(meta.prompt)
    default = prompts.index("Best budget gaming laptops")
    a, b = st.columns([3, 1])
    q = a.selectbox("Question", prompts, index=default)
    run = b.selectbox("Run", ["All 5 runs"] + [f"Run {i}" for i in range(1, 6)])
    sub = cit[cit.prompt == q]
    if run != "All 5 runs":
        sub = sub[sub.run == int(run[-1])]
    sets = {e: sub[sub.engine == e].domain.value_counts() for e in E}
    cols = st.columns(3)
    for col, e in zip(cols, E):
        others = set().union(*[set(sets[o].index) for o in E if o != e])
        n_cited = len(sets[e])
        with col:
            st.markdown(f'<div class="engine-head" style="--c:{C[e]}"><b>{N[e]}</b>'
                        f'<span class="count">{n_cited} website{"s" if n_cited != 1 else ""}</span></div>', unsafe_allow_html=True)
            if n_cited == 0:
                st.markdown(f'<p class="note">No citations for this question{"" if run == "All 5 runs" else " in this run"}.</p>',
                            unsafe_allow_html=True)
            rows = []
            for dom, cnt in sets[e].head(12).items():
                shared = [o for o in E if o != e and dom in sets[o].index]
                tag = "".join(dot(o) for o in shared)
                rows.append(f'<div class="dom{" shared" if shared else ""}"><span>{tag}{dom}</span>'
                            f'<small>{cnt}×</small></div>')
            st.markdown("".join(rows), unsafe_allow_html=True)
            if n_cited > 12:
                st.markdown(f'<p class="note">and {n_cited - 12} more</p>', unsafe_allow_html=True)
    pair_txt = []
    for x, y in itertools.combinations(E, 2):
        sx, sy = set(sets[x].index), set(sets[y].index)
        if sx and sy:
            pair_txt.append(f"{N[x]} and {N[y]} share {len(sx & sy)} of {len(sx | sy)}")
    st.markdown(f'<p class="note">Bold websites are cited by more than one engine; the dots show which other engines '
                f'cited them. {"; ".join(pair_txt) + "." if pair_txt else ""} Counts show how many citations '
                f'each website received across the selected runs.</p>', unsafe_allow_html=True)

    st.markdown("## What the analysis found")
    findings = [
        ("The engines draw on largely separate sources.",
         "86% of cited websites are cited by only one engine. Only 26 websites are cited by all three, yet they receive 13% of all citations."),
        ("Each engine has a sourcing profile of its own.",
         "OpenAI sends 29% of its citations to government sites and almost never cites news; Claude relies on brands and blogs (83%); Perplexity has the most balanced mix."),
        ("The source network is a small world held together by a few hubs.",
         "Websites form tight topic clusters, and forbes.com bridges 13 topic categories. It is cited by Perplexity and Claude but never by OpenAI."),
        ("Each engine writes in a recognizable style.",
         "A text classifier identifies the engine on unseen questions with macro-F1 0.82. Perplexity and OpenAI write more authoritatively; Claude is the most neutral."),
        ("Shared sources make answers somewhat more alike, but engine identity matters more.",
         "Controlling for engine and question, going from no shared websites to identical ones raises text similarity by 0.12 on a typical 0.47."),
    ]
    for t, body in findings:
        st.markdown(f'<div class="finding"><b>{t}</b><br>{body}</div>', unsafe_allow_html=True)


def page_network():
    d = core()
    cit, meta = d["cit"], d["meta"]
    B, D, P, prompts, domains = networks()
    st.markdown("# The citation network")
    st.markdown('<p class="lead">Every citation links an engine to a website. Filter by topic to see which sources each '
                'engine relies on, and which ones they share.</p>', unsafe_allow_html=True)
    cats = sorted(meta.category.unique())
    a, b = st.columns([3, 1])
    pick = a.multiselect("Topics", cats, default=[], placeholder="All topics")
    top_n = b.slider("Websites shown", 15, 80, 40, step=5)
    sub = cit if not pick else cit[cit.category.isin(pick)]
    top = sub.domain.value_counts().head(top_n)
    G = nx.Graph()
    for (e, dom), w in sub[sub.domain.isin(top.index)].groupby(["engine", "domain"]).size().items():
        G.add_edge(e, dom, weight=int(w))
    fixed = {"perplexity": (-1, 0.75), "claude": (1, 0.75), "openai": (0, -1)}
    fixed = {k: v for k, v in fixed.items() if k in G}
    pos = nx.spring_layout(G, pos=fixed, fixed=list(fixed) or None, weight="weight", seed=42, k=0.9, iterations=300)
    labelled = set(top.head(18).index)
    fig = go.Figure()
    for e in E:
        xs, ys = [], []
        for u, v in G.edges(e) if e in G else []:
            xs += [pos[u][0], pos[v][0], None]
            ys += [pos[u][1], pos[v][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C[e], width=1), opacity=0.4,
                                 hoverinfo="skip", showlegend=False))
    doms = [n for n in G if n not in E]
    n_eng = cit.groupby("domain").engine.nunique()
    for t in A.TYPE_ORDER:
        nodes = [n for n in doms if A.source_type(n) == t]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", name=t,
            text=[n if n in labelled else "" for n in nodes], textposition="bottom center",
            textfont=dict(size=10, color=SLATE), hovertext=nodes,
            marker=dict(size=[7 + 1.6 * np.sqrt(top[n]) * 2 for n in nodes], color=A.TYPE_COLORS[t],
                        line=dict(color="white", width=1.5)),
            customdata=[[top[n], int(n_eng[n])] for n in nodes],
            hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]} citations<br>cited by %{customdata[1]} engine(s)<extra>" + t + "</extra>"))
    for e in E:
        if e in G:
            fig.add_trace(go.Scatter(x=[pos[e][0]], y=[pos[e][1]], mode="markers+text", text=[N[e]],
                                     textfont=dict(color="white", size=12, family="Archivo, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"), showlegend=False,
                                     marker=dict(size=58, color=C[e], line=dict(color="white", width=2)),
                                     hovertemplate=f"<b>{N[e]}</b><extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(title="Engines and their most cited websites (node color = source type)",
                      legend=dict(orientation="h", y=-0.05, yanchor="top"))
    chart(fig, 640)
    takeaway("Websites in the middle are cited by more than one engine; those near an engine belong mostly to it. "
             "The 18 most cited websites are labelled; hover over any other dot to see its name and citations.")

    st.markdown("## Where each engine's citations come from")
    mix = (pd.crosstab(sub.engine, sub.stype, normalize="index") * 100).reindex(index=E, columns=A.TYPE_ORDER).fillna(0)
    long = mix.reset_index().melt(id_vars="engine", var_name="Source type", value_name="Share")
    long["Engine"] = long.engine.map(N)
    fig = px.bar(long, y="Engine", x="Share", color="Source type", orientation="h",
                 color_discrete_map=A.TYPE_COLORS, category_orders={"Engine": [N[e] for e in E], "Source type": A.TYPE_ORDER},
                 text=long.Share.map(lambda v: f"{v:.0f}%" if v >= 6 else ""))
    fig.update_traces(marker_line_color="white", marker_line_width=2, textfont_color="white")
    fig.for_each_trace(lambda t: t.update(textfont_color=INK) if t.name == "Brands, blogs & other" else None)
    fig.update_layout(xaxis_title="share of citations (%)", yaxis_title="", xaxis_range=[0, 100])
    chart(fig, 300)
    takeaway("Across all topics, OpenAI sends 29% of its citations to government sites, Claude 83% to brands and blogs, "
             "and Perplexity spreads across academic, review, news and health sources.")

    st.markdown("## Who are the authorities?")
    cent = centrality()
    a, b = st.columns([1, 3])
    measure = a.radio("Rank by", ["PageRank", "Degree", "Betweenness", "Eigenvector", "Closeness"])
    a.markdown('<p class="note"><b>PageRank</b>: co-cited with important sites. <b>Degree</b>: co-cited with many sites. '
               '<b>Betweenness</b>: bridges topic areas. <b>Eigenvector</b>: sits in the dense core. '
               '<b>Closeness</b>: few steps from everything.</p>', unsafe_allow_html=True)
    t15 = cent.sort_values(measure, ascending=False).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=t15[measure], y=t15.index, orientation="h",
                           marker_color=[A.TYPE_COLORS[s] for s in t15["Source type"]],
                           customdata=t15[["Source type", "Prompts citing", "Engines citing"]],
                           hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]} prompts, "
                                         "%{customdata[2]} engine(s)<extra></extra>"))
    fig.update_layout(title=f"Top 15 websites by {measure}", xaxis_title=measure, yaxis_title="")
    with b:
        chart(fig, 480)
    takeaway("forbes.com leads on every measure and bridges more topics than any other site (betweenness 0.65, "
             "four times the next). Review sites form the core; health sites matter mostly within health.")


def page_overlap():
    d = core()
    cit, ret, meta = d["cit"], d["ret"], d["meta"]
    st.markdown("# How much do the engines agree?")
    st.markdown('<p class="lead">Overlap is measured with Jaccard similarity: the share of websites two engines have in '
                'common, from 0 (none) to 1 (identical).</p>', unsafe_allow_html=True)
    rows = []
    for cat in ["All topics"] + sorted(meta.category.unique()):
        s = cit if cat == "All topics" else cit[cit.category == cat]
        sets = {e: set(s[s.engine == e].domain) for e in E}
        rows.append({"Topic": cat, **{f"{N[a]} vs {N[b]}": A.jaccard(sets[a], sets[b]) for a, b in itertools.combinations(E, 2)}})
    ov = pd.DataFrame(rows).set_index("Topic")
    fig = px.imshow(ov.round(2), text_auto=".2f", color_continuous_scale=["#FFFFFF", "#9CC3EC", "#1757AC"],
                    zmin=0, zmax=0.3, aspect="auto")
    fig.update_layout(title="Website overlap between engines, by topic", coloraxis_colorbar_title="Jaccard",
                      xaxis_side="top", xaxis_title="", yaxis_title="")
    chart(fig, 560)
    takeaway("Overlap is low everywhere (0.05 to 0.11 overall). Claude and OpenAI share almost nothing on health "
             "and fitness; overlap is highest for business software, tech and travel.")

    st.markdown("## Does asking again give the same sources?")
    stab = []
    for (e, p), g in cit.groupby(["engine", "prompt"]):
        sets = [set(x.domain) for _, x in g.groupby("run")]
        stab += [{"Engine": N[e], "Overlap between two runs": A.jaccard(a, b)} for a, b in itertools.combinations(sets, 2)]
    stab = pd.DataFrame(stab)
    c1, c2 = st.columns(2)
    fig = px.box(stab, x="Engine", y="Overlap between two runs", color="Engine", color_discrete_map=ENGINE_MAP,
                 category_orders={"Engine": [N[e] for e in E]}, points=False)
    fig.update_layout(showlegend=False, title="Run-to-run stability")
    with c1:
        chart(fig, 380)
    growth = []
    for e in E:
        seen = set()
        for r in range(1, 6):
            seen |= set(cit[(cit.engine == e) & (cit.run == r)].domain)
            growth.append({"Engine": N[e], "Runs": r, "Unique websites": len(seen)})
    fig = px.line(pd.DataFrame(growth), x="Runs", y="Unique websites", color="Engine", markers=True,
                  color_discrete_map=ENGINE_MAP)
    fig.update_traces(line_width=2.5, marker=dict(size=9, line=dict(color="white", width=2)))
    fig.update_layout(title="Source pool keeps growing with each run", xaxis_dtick=1)
    with c2:
        chart(fig, 380)
    takeaway("Perplexity is the most repeatable: two runs share 77% of their websites, against about 54% for Claude and OpenAI. "
             "OpenAI's pool of sources doubles over five runs; Perplexity's grows by only 24%.")

    st.markdown("## Does rewording the question change the sources?")
    para = {"Which CRM software is best in 2026?": "What are the best CRM software in 2026?",
            "Natural ways to lower blood pressure": "How to lower blood pressure naturally",
            "What are the top laptops for college students in 2026?": "Best laptops for college students 2026",
            "What's the best way to invest in index funds?": "How to invest in index funds",
            "Top project management tools for small teams": "Best project management tools for small teams"}
    rows = []
    for pa, orig in para.items():
        for e in E:
            a_ = cit[(cit.engine == e) & (cit.prompt == orig)].groupby("run").domain.apply(set).tolist()
            b_ = cit[(cit.engine == e) & (cit.prompt == pa)].groupby("run").domain.apply(set).tolist()
            if a_ and b_:
                rows.append({"Engine": N[e], "Same wording": np.mean([A.jaccard(x, y) for x, y in itertools.combinations(a_, 2)]) if len(a_) > 1 else np.nan,
                             "Reworded": np.mean([A.jaccard(x, y) for x in a_ for y in b_])})
    rob = pd.DataFrame(rows).groupby("Engine")[["Same wording", "Reworded"]].mean().reindex([N[e] for e in E])
    long = rob.reset_index().melt(id_vars="Engine", var_name="Comparison", value_name="Overlap")
    fig = px.bar(long, x="Engine", y="Overlap", color="Comparison", barmode="group", text_auto=".2f",
                 color_discrete_map={"Same wording": INK, "Reworded": "#9AA6B5"})
    fig.update_layout(title="Website overlap: asking again vs rewording (5 reworded questions)", yaxis_range=[0, 1])
    chart(fig, 360)
    with st.expander("See the 5 reworded questions"):
        st.dataframe(pd.DataFrame({"Original question": list(para.values()), "Reworded version": list(para.keys())}),
                     hide_index=True, use_container_width=True)
    takeaway("Rewording changes the sources more than asking again, most of all for Perplexity (0.61 to 0.37). "
             "Based on 5 reworded questions, so indicative.")

    st.markdown("## From retrieved to cited")
    rows = []
    for e in ["perplexity", "claude"]:
        for (p, r), g in ret[ret.engine == e].groupby(["prompt", "run"]):
            rs = set(g.domain)
            cs = set(cit[(cit.engine == e) & (cit.prompt == p) & (cit.run == r)].domain)
            rows.append({"Engine": N[e], "Retrieved": len(rs), "Cited": len(cs), "Share cited": len(rs & cs) / len(rs)})
    f = pd.DataFrame(rows).groupby("Engine").mean()
    cols = st.columns(2)
    for col, e in zip(cols, ["perplexity", "claude"]):
        with col:
            st.markdown(f'<div class="engine-head" style="--c:{C[e]}"><b>{N[e]}</b></div>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Retrieved per run", f"{f.loc[N[e], 'Retrieved']:.1f}")
            m2.metric("Cited per run", f"{f.loc[N[e], 'Cited']:.1f}")
            m3.metric("Share cited", f"{f.loc[N[e], 'Share cited']:.0%}")
    takeaway("Both engines read 8 to 9 websites per answer and credit about 60% of them.")


def page_communities():
    d = core()
    meta, cit = d["meta"], d["cit"]
    B, D, P, prompts, domains = networks()
    st.markdown("# Topic clusters found from citations alone")
    st.markdown('<p class="lead">Two questions are linked when their answers cite the same websites. Community detection '
                'then groups the questions without reading any text. Do the groups match the real topics?</p>',
                unsafe_allow_html=True)
    a, b = st.columns([1, 1])
    algo = a.selectbox("Algorithm", ["Louvain", "Greedy modularity", "Label propagation"])
    res = b.slider("Resolution (higher = more, smaller groups)", 0.5, 2.0, 1.0, 0.1,
                   disabled=algo == "Label propagation")
    out = A.communities(P, meta, res, algo)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Communities", len(out["comms"]))
    m2.metric("Modularity", f"{out['modularity']:.2f}")
    m3.metric("Agreement with topics (NMI)", f"{out['nmi']:.2f}")
    m4.metric("Agreement with topics (ARI)", f"{out['ari']:.2f}")
    cat = meta.set_index("prompt").category
    ct = pd.crosstab(cat[prompts], out["labels"][prompts])
    ct.columns = [f"C{c}" for c in ct.columns]
    order = ct.idxmax(axis=1).map(lambda c: int(c[1:])).sort_values().index
    fig = px.imshow(ct.loc[order], text_auto=True, aspect="auto",
                    color_continuous_scale=["#FFFFFF", "#9CC3EC", "#1757AC"])
    fig.update_traces(texttemplate="%{z}", textfont_size=11)
    fig.update_layout(title="Number of questions from each topic in each community", coloraxis_showscale=False,
                      xaxis_title="community (from citations only)", yaxis_title="")
    chart(fig, 520)
    rows = [{"Community": f"C{i}", "Questions": len(c),
             "Most cited websites": ", ".join(cit[cit.prompt.isin(c)].domain.value_counts().head(5).index)}
            for i, c in enumerate(out["comms"])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    takeaway("With the default settings, health and finance are recovered perfectly, related topics merge "
             "(business software with careers, tech with food), and travel forms its own group. NMI and ARI are measured "
             "on the 100 questions in the 10 topic categories.")

    st.markdown("## The island method")
    st.markdown('<p class="note">Two websites are linked when they are cited for the same question. Raise the water level to '
                'keep only links shared by more questions; weak ties disappear and tight islands of sources remain.</p>',
                unsafe_allow_html=True)
    level = st.slider("Water level (links shared by more than this many questions)", 1, 7, 3)
    isl = A.islands(D, level)
    deg = pd.Series({dd: B.degree(dd) for dd in domains})
    if not isl:
        st.info("No islands of 3 or more websites at this level. Lower the water level.")
    for c in isl[:8]:
        members = sorted(c, key=lambda x: -deg[x])
        topics_ = cat.reindex([p for x in c for p in B.neighbors(x)]).value_counts().index[:2]
        st.markdown(f'<div class="finding"><b>{len(c)} websites, mainly {" and ".join(topics_)}</b><br>'
                    f'{", ".join(members[:10])}{" …" if len(members) > 10 else ""}</div>', unsafe_allow_html=True)
    takeaway("At level 3 the network splits into a tech and business island led by forbes.com and review sites, "
             "a health island led by cdc.gov and Cleveland Clinic, and finance islands.")


def page_language():
    ans = tone()
    st.markdown("# How the engines write")
    st.markdown('<p class="lead">The same questions, answered in three distinct styles. Explore length and readability, '
                'favorite word pairs, the topics hidden in the text, and tone.</p>', unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Writing features", "Word pairs", "Topics", "Tone and authority"])
    with t1:
        feats = {"Words per answer": "words", "Words per sentence": "words_per_sentence",
                 "Reading ease (Flesch, higher = easier)": "reading_ease", "Bullet points": "bullets",
                 "Headings": "headings", "Numbers and figures": "numbers"}
        f = st.radio("Feature", list(feats), horizontal=True)
        dd = ans.assign(Engine=ans.engine.map(N))
        fig = px.box(dd, x="Engine", y=feats[f], color="Engine", color_discrete_map=ENGINE_MAP, points=False,
                     category_orders={"Engine": [N[e] for e in E]})
        fig.update_layout(showlegend=False, yaxis_title=f, title=f"{f} by engine")
        chart(fig, 420)
        takeaway("OpenAI writes the longest answers (median 373 words) with the most bullets, headings and figures. "
                 "Claude writes the longest sentences (29 words) and the hardest text to read.")
    with t2:
        e = st.radio("Engine", [N[x] for x in E], horizontal=True, key="coll")
        key = [x for x in E if N[x] == e][0]
        st.dataframe(A.collocations(ans[ans.engine == key].clean), hide_index=True, use_container_width=True)
        takeaway("Word pairs are ranked by how strongly the two words go together (PMI) and sorted by count. "
                 "Claude refers readers to professionals (<i>healthcare provider</i>); OpenAI is the most concrete "
                 "(<i>macbook air</i>, <i>greek yogurt</i>); Perplexity uses comparison language (<i>paid plans</i>, <i>entry level</i>).")
    with t3:
        k = st.slider("Number of topics (NMF)", 6, 14, 10)
        tm = topics(k)
        m1, m2 = st.columns(2)
        m1.metric("Agreement with real topics (NMI)", f"{tm['nmi']:.2f}")
        m2.metric("Agreement with real topics (ARI)", f"{tm['ari']:.2f}")
        ct = pd.crosstab(ans.category, tm["topic"])
        ct.columns = [f"T{t}: " + ", ".join(tm["words"][t].split(", ")[:3]) for t in ct.columns]
        fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale=["#FFFFFF", "#9CC3EC", "#1757AC"])
        fig.update_layout(title="Answers from each category in each topic", coloraxis_showscale=False,
                          xaxis_title="", yaxis_title="", xaxis_tickangle=-35)
        chart(fig, 560)
        takeaway("With 10 topics, health and finance map one to one, business software splits into CRM, project "
                 "management and accounting, and reworded questions land with their originals.")
    with t4:
        st.markdown('<p class="note"><b>Sentiment</b> is VADER\'s score from −1 (negative) to +1 (positive), averaged over '
                    'sentences. <b>Authority</b> combines verdicts (<i>my top pick</i>), directives (<i>choose</i>, '
                    '<i>avoid</i>), certainty words (<i>must</i>, <i>essential</i>) and figures; answers are split into '
                    'thirds: authoritative, moderate and neutral.</p>', unsafe_allow_html=True)
        group = st.radio("Compare by", ["Debated vs other questions", "Intent", "Topic"], horizontal=True)
        col = {"Debated vs other questions": "debated", "Intent": "intent", "Topic": "category"}[group]
        dd = ans.assign(Engine=ans.engine.map(N))
        c1, c2 = st.columns(2)
        for colw, metric, title in [(c1, "sentiment", "Mean sentiment"), (c2, "authority", "Mean authority score")]:
            g = dd.groupby([col, "Engine"])[metric].mean().reset_index()
            fig = px.bar(g, x=col, y=metric, color="Engine", barmode="group", color_discrete_map=ENGINE_MAP,
                         category_orders={"Engine": [N[e] for e in E]})
            fig.update_layout(title=title, xaxis_title="", yaxis_title="", xaxis_tickangle=-30 if col == "category" else 0)
            with colw:
                chart(fig, 420)
        split = (pd.crosstab(dd.Engine, dd.tone, normalize="index") * 100).reindex([N[e] for e in E])
        long = split.reset_index().melt(id_vars="Engine", var_name="Style", value_name="Share")
        fig = px.bar(long, y="Engine", x="Share", color="Style", orientation="h",
                     color_discrete_map={"Authoritative": INK, "Moderate": "#7F8B9C", "Neutral": "#D5DBE3"},
                     category_orders={"Style": ["Authoritative", "Moderate", "Neutral"], "Engine": [N[e] for e in E]},
                     text=long.Share.map(lambda v: f"{v:.0f}%"))
        fig.update_traces(marker_line_color="white", marker_line_width=2, textfont_color="white")
        fig.for_each_trace(lambda t: t.update(textfont_color=INK) if t.name == "Neutral" else None)
        fig.update_layout(title="Share of answers by style", xaxis_title="share of answers (%)", yaxis_title="")
        chart(fig, 280)
        takeaway("Claude is the most positive but the most neutral: 45% of its answers commit to nothing. "
                 "Perplexity directs and OpenAI recommends. On debated questions every engine becomes less positive "
                 "and less authoritative.")


def page_prediction():
    st.markdown("# Can you tell which engine wrote an answer?")
    st.markdown('<p class="lead">A linear classifier learns each engine\'s wording. It is always tested on questions it '
                'never saw in training (5-fold cross-validation grouped by question), so it has to learn style, not topic.</p>',
                unsafe_allow_html=True)
    clf = classifier()
    m1, m2, m3 = st.columns(3)
    m1.metric("Words (linear SVM, macro-F1)", f"{clf['f1']:.2f}")
    m2.metric("Formatting only (macro-F1)", f"{clf['f1_style']:.2f}")
    m3.metric("Chance", "0.33")
    c1, c2 = st.columns([1, 1.2])
    cm = pd.DataFrame(clf["cm"], index=[N[e] for e in E], columns=[N[e] for e in E])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale=["#FFFFFF", "#9CC3EC", "#1757AC"])
    fig.update_layout(title="Actual (rows) vs predicted (columns)", coloraxis_showscale=False,
                      xaxis_title="predicted", yaxis_title="actual")
    colored = [f"<b><span style='color:{TEXT[e]}'>{N[e]}</span></b>" for e in E]
    fig.update_xaxes(tickvals=[N[e] for e in E], ticktext=colored)
    fig.update_yaxes(tickvals=[N[e] for e in E], ticktext=colored)
    with c1:
        chart(fig, 400)
    with c2:
        st.markdown("### Words that give each engine away")
        for e in E:
            st.markdown(f'<div class="engine-head" style="--c:{C[e]}"><b>{N[e]}</b></div>'
                        f'<p class="note">{", ".join(clf["words"][e])}</p>', unsafe_allow_html=True)
    takeaway("Claude is recognized 99% of the time and OpenAI 96%. Perplexity is the hard case: 43% of its answers "
             "are mistaken for OpenAI, because the two write in a similar structured, advice-list style.")

    st.markdown("## Text, citations or both?")
    st.markdown('<p class="note">The same task with three feature sets: the answer\'s words, its citations (which websites it '
                'cites and their position in the network), and both. Only answers with citations are used.</p>',
                unsafe_allow_html=True)
    if st.button("Run the comparison (about 30 seconds)") or "fc" in st.session_state:
        st.session_state["fc"] = True
        fc = feature_comp()
        fig = px.bar(fc, x="Macro-F1", y="Features", color="Features", facet_col="Target", orientation="h",
                     text_auto=".2f", color_discrete_sequence=["#9CC3EC", "#5B8FD0", "#1757AC"],
                     category_orders={"Features": ["Text only", "Network only", "Text + network"]})
        fig.update_layout(showlegend=False, xaxis_range=[0, 1], xaxis2_range=[0, 1])
        fig.for_each_annotation(lambda a: a.update(text="Predicting the " + a.text.split("=")[-1].lower()))
        chart(fig, 330)
        takeaway("Citations alone identify the engine well (0.71) and add a little to text (0.86). For topic, text "
                 "is best (0.75): cited websites are either too general or too specific, and they reflect each engine's habits.")


def page_combined():
    d = core()
    st.markdown("# Do shared sources mean shared answers?")
    st.markdown('<p class="lead">For every pair of answers to the same question, compare how many websites they share '
                'with how similar their text is (TF-IDF cosine similarity).</p>', unsafe_allow_html=True)
    X, S, pairs = similarity()
    pair_names = sorted(pairs.pair.unique())
    pick = st.multiselect("Engine pairs", pair_names,
                          default=[p for p in pair_names if p.split(" vs ")[0] != p.split(" vs ")[1]])
    sub = pairs[pairs.pair.isin(pick)]
    if sub.empty:
        st.info("Choose at least one engine pair.")
        return
    bins = pd.cut(sub.cit_jaccard, [-0.01, 0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    bm = sub.groupby(bins, observed=True).agg(x=("cit_jaccard", "mean"), y=("text_cos", "mean"), n=("text_cos", "size"))
    bm = bm[bm.n >= 10]
    show = sub.sample(min(len(sub), 3000), random_state=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=show.cit_jaccard, y=show.text_cos, mode="markers", name="answer pair",
                             marker=dict(size=5, color="#5B8FD0", opacity=0.25), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=bm.x, y=bm.y, mode="lines+markers", name="average",
                             line=dict(color=INK, width=3), marker=dict(size=10, line=dict(color="white", width=2)),
                             hovertemplate="overlap %{x:.2f}<br>similarity %{y:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="websites in common (Jaccard)", yaxis_title="text similarity (cosine)",
                      title=f"{len(sub):,} answer pairs")
    chart(fig, 460)
    from scipy.stats import spearmanr
    rho = spearmanr(sub.cit_jaccard, sub.text_cos).statistic
    b, lo, hi, m = combined_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Spearman correlation (selected pairs)", f"{rho:.2f}")
    c2.metric("Effect of identical vs no shared websites", f"+{b:.2f}", help="Fixed-effects regression controlling for engine pair and question")
    c3.metric("95% confidence interval", f"{lo:.2f} to {hi:.2f}")
    takeaway("Across engines the link is weak (Spearman 0.11) but real. Controlling for engine pair and question, "
             "identical sources raise text similarity by 0.12 on a typical 0.47. Select same-engine pairs to see how "
             "much stronger the raw link looks when style is shared too.")

    st.markdown("## Do topics that share sources share language?")
    mp = m["pairs"]
    fig = go.Figure()
    for same, name, color, size in [(False, "different topic", "#C9D1DB", 5), (True, "same topic", "#1757AC", 7)]:
        q = mp[mp.same == same]
        fig.add_trace(go.Scatter(x=q.citation, y=q.text, mode="markers", name=name,
                                 marker=dict(size=size, color=color, opacity=0.6), hoverinfo="skip"))
    fig.update_layout(xaxis_title="websites in common between two questions (Jaccard)",
                      yaxis_title="text similarity of their answers", title=f"Mantel test: r = {m['r']:.2f}, p = {m['p']:.3f}")
    chart(fig, 420)
    takeaway(f"Across the 100 topical questions, questions that share sources also share vocabulary (r = {m['r']:.2f}, "
             "999 permutations). Same-topic pairs sit higher on both axes.")


def page_about():
    d = core()
    meta = d["meta"]
    st.markdown("# About the data")
    st.markdown('<p class="lead">Data I collected through each engine\'s API for my capstone project, analyzed here with '
                'network analysis and text processing for DATA 620.</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.link_button("Dataset (CSV)", A.LINKS["dataset"], use_container_width=True)
    c2.link_button("Prompt list (prompts.py)", A.LINKS["prompts"], use_container_width=True)
    c3.link_button("Analysis notebook", A.LINKS["notebook"], use_container_width=True)
    c4.link_button("GitHub repository", A.LINKS["repo"], use_container_width=True)
    m = st.columns(4)
    m[0].metric("Questions", "115")
    m[1].metric("Runs per engine", "5")
    m[2].metric("Answers", f"{len(d['ans']):,}")
    m[3].metric("Citations", f"{len(d['cit']):,}")
    st.markdown("## The questions")
    a, b = st.columns([2, 1])
    cats = a.multiselect("Topic", sorted(meta.category.unique()), placeholder="All topics")
    intent = b.selectbox("Intent", ["All", "commercial", "informational"])
    t = meta.copy()
    if cats:
        t = t[t.category.isin(cats)]
    if intent != "All":
        t = t[t.intent == intent]
    st.dataframe(t.rename(columns={"prompt": "Question", "category": "Topic", "intent": "Intent"}),
                 hide_index=True, use_container_width=True, height=360)
    st.markdown("## Method in brief")
    st.markdown("""
- **Network analysis:** a 2-mode network of questions and cited websites, projected onto websites and onto questions;
  centrality, the island method and community detection (Louvain, greedy modularity, label propagation).
- **Text processing:** answers cleaned of links and domain names; TF-IDF, cosine similarity, collocations (PMI),
  NMF topic modeling, VADER sentiment and an authority score.
- **Evaluation:** classifiers scored by macro-F1 with cross-validation grouped by question; communities and topics
  compared with the real categories by NMI and ARI; a fixed-effects regression and a Mantel test link sources and text.
""")
    st.markdown("## Limitations")
    st.markdown("""
- 115 questions from one collection period; the debated and reworded groups have only 5 questions each.
- Claude cites in only about 40% of runs, so its citation network is smaller.
- Websites are grouped by domain, and source types use a simple hand-made scheme.
- Sentiment and authority use word lists; VADER reads topic words such as *pain* as negative.
""")
    st.markdown('<p class="note">Mehreen Ali Gillani<br>DATA 620 Final Project<br>Instructor: Professor Alain Ledon</p>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- navigation
with st.sidebar:
    st.markdown('<div class="sidebar-title">Where AI search engines get their answers</div>'
                '<div class="sidebar-sub">DATA 620 Final Project<br>Mehreen Ali Gillani</div>', unsafe_allow_html=True)
    st.markdown('<div class="legend">' + "".join(f'<span>{dot(e)}{N[e]}</span>' for e in E) + '</div>',
                unsafe_allow_html=True)

pg = st.navigation([
    st.Page(page_overview, title="Overview", icon=":material/travel_explore:", default=True),
    st.Page(page_network, title="Citation network", icon=":material/hub:", url_path="network"),
    st.Page(page_overlap, title="Agreement and stability", icon=":material/join_inner:", url_path="overlap"),
    st.Page(page_communities, title="Topic clusters", icon=":material/bubble_chart:", url_path="clusters"),
    st.Page(page_language, title="How they write", icon=":material/edit_note:", url_path="language"),
    st.Page(page_prediction, title="Spot the engine", icon=":material/psychology:", url_path="prediction"),
    st.Page(page_combined, title="Sources vs answers", icon=":material/compare_arrows:", url_path="combined"),
    st.Page(page_about, title="About the data", icon=":material/description:", url_path="about"),
])
pg.run()
