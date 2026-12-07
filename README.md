# Where Is Robotics Research Heading? arXiv Robotics Papers, 2018 to 2026
Finn Jensen

## Overview and Goal

As software agents and frontier AI models have become more powerful, the
expansion of AI beyond software and into the physical world has become a
hot topic in the news. Some believe that full-scale robotics is still
far off, while others believe that robotics “ChatGPT moment” is imminent
Tesla, for example, has been shifting its focus away from traditional
automotive manufacturing towards humanoid robots with Optimus.
Additionally, funding in private markets has also accelerated rapidly,
with investment in humanoid robotics startups more than doubling from
2025 to 2026 (Lichtenberg).

Correspondingly, I have become fascinated by humanoids. I have
hypothesized that consumer AI agents will not be truly unlocked until
they have a physical component to pair with (e.g., so someone like a
lazy college student can instruct their agent to do laundry). As this
field emerges, I wanted to track how it is changing, how progress has
evolved, and where it might be going.

To do this, I decided to use arXiv, an open-access repository of
research papers. I collected every paper in the Robotics category
(cs.RO) since 2018 using the arXiv API. I then explored the data,
cleaned it, and ran several analyses.

### Key Questions

1.  Which robotics subfields have grown fastest on arXiv since 2018, and
    when did humanoids take off?
2.  Within robot learning, which methods are driving the growth, how do
    they combine, and how has the share of learning-based humanoid
    research evolved?

\*Lichtenberg citation: Lichtenberg, N. (2026, November 30). Investors
have put nearly \$12 billion into humanoid robots this year. Fortune.
https://finance.yahoo.com/technology/ai/articles/investors-put-nearly-12-billion-153137597.html

## Setup

``` python
import os
import time
import glob
import xml.etree.ElementTree as ET

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

data_dir = "robotics_data"
os.makedirs(data_dir + "/arxiv", exist_ok=True)

request_headers = {"User-Agent": "data-wrangling-class-project/1.0"}
```

## arXiv Papers

### Collect

The arXiv API returns XML (an Atom feed), at most 2,000 papers per
request, and asks for a 3 second pause between requests. I go one month
at a time, save each month to its own CSV, and then use `glob` to read
them all back.

``` python
arxiv_api_url = "https://export.arxiv.org/api/query"
namespaces = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
    "arxiv": "http://arxiv.org/schemas/atom",
}

start_month = "2018-01"
end_month = "2026-11"      # last complete month


def parse_arxiv_feed(xml_text):
    """Turn one page of arXiv XML into (total number of results, list of paper dicts)."""
    root = ET.fromstring(xml_text)
    total = int(root.find("opensearch:totalResults", namespaces).text)
    papers = []
    for entry in root.findall("atom:entry", namespaces):
        authors = [a.find("atom:name", namespaces).text for a in entry.findall("atom:author", namespaces)]
        primary = entry.find("arxiv:primary_category", namespaces)
        papers.append({
            "arxiv_url": entry.find("atom:id", namespaces).text,
            "published": entry.find("atom:published", namespaces).text,
            "updated": entry.find("atom:updated", namespaces).text,
            "title": entry.find("atom:title", namespaces).text,
            "abstract": entry.find("atom:summary", namespaces).text,
            "authors": "; ".join(authors),
            "primary_category": primary.get("term") if primary is not None else None,
            "categories": " ".join(c.get("term") for c in entry.findall("atom:category", namespaces)),
        })
    return total, papers


def fetch_arxiv_month(month, page_size=2000, pause=3.0, max_tries=5):
    """Download every cs.RO paper submitted in one month (month is a pandas Period)."""
    first = month.start_time.strftime("%Y%m%d") + "0000"
    last = month.end_time.strftime("%Y%m%d") + "2359"
    query = f"cat:cs.RO AND submittedDate:[{first} TO {last}]"
    papers, start, total = [], 0, None
    while total is None or start < total:
        params = {"search_query": query, "start": start, "max_results": page_size,
                  "sortBy": "submittedDate", "sortOrder": "ascending"}
        for attempt in range(max_tries):
            time.sleep(pause)
            try:
                r = requests.get(arxiv_api_url, params=params, headers=request_headers, timeout=90)
                if r.status_code == 200:
                    total, page = parse_arxiv_feed(r.text)
                    # arXiv sometimes sends back an empty page by mistake, so retry those
                    if page or total == 0:
                        break
            except (requests.RequestException, ET.ParseError):
                pass
            time.sleep(pause * (attempt + 2))
        else:
            raise RuntimeError(f"arXiv kept failing for {month} at start={start}")
        papers.extend(page)
        start += page_size
    return pd.DataFrame(papers)


months = pd.period_range(start_month, end_month, freq="M")
for month in months:
    path = f"{data_dir}/arxiv/cs_RO_{month}.csv"
    if not os.path.exists(path):
        fetch_arxiv_month(month).to_csv(path, index=False)
```

``` python
arxiv_files = sorted(glob.glob(f"{data_dir}/arxiv/cs_RO_*.csv"))
papers_raw = pd.concat([pd.read_csv(f) for f in arxiv_files], ignore_index=True)
print(len(arxiv_files), "monthly files")
print(papers_raw.shape)
papers_raw.head()
```

    107 monthly files
    (60486, 8)

<div>

|  | arxiv_url | published | updated | title | abstract | authors | primary_category | categories |
|----|----|----|----|----|----|----|----|----|
| 0 | http://arxiv.org/abs/1801.00385v2 | 2018-01-01T03:19:01Z | 2018-04-16T00:18:17Z | Interactive Co-Design of Form and Function for... | Our goal is to make robotics more accessible t... | Ruta Desai; Beichen Li; Ye Yuan; Stelian Coros | cs.RO | cs.RO |
| 1 | http://arxiv.org/abs/1801.00527v3 | 2018-01-01T23:41:50Z | 2018-05-28T21:26:37Z | Freeform Assembly Planning | 3D printing enables the fabrication of complex... | Matthew K. Gelber; Greg Hurst; Rohit Bhargava | cs.CE | cs.CE cs.CC cs.DS cs.RO |
| 2 | http://arxiv.org/abs/1801.00600v3 | 2018-01-02T10:35:05Z | 2020-06-30T08:29:55Z | Static Free Space Detection with Laser Scanner... | Drivable free space information is vital for a... | Hesham M. Eraqi; Jens Honer; Sebastian Zuther | cs.RO | cs.RO |
| 3 | http://arxiv.org/abs/1801.00618v1 | 2018-01-02T11:55:51Z | 2018-01-02T11:55:51Z | Input to State Stability of Bipedal Walking Ro... | Bipedal robots are a prime example of systems ... | Shishir Kolathaya; Jacob Reher; Aaron D. Ames | math.OC | math.OC cs.RO |
| 4 | http://arxiv.org/abs/1801.00680v3 | 2018-01-02T15:15:35Z | 2019-02-12T18:40:09Z | Sampling-Based Methods for Factored Task and M... | This paper presents a general-purpose formulat... | Caelan Reed Garrett; Tomás Lozano-Pérez; Lesli... | cs.RO | cs.RO |

</div>

### Explore

Looking for areas where we might need to clean the data

``` python
papers_raw.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 60486 entries, 0 to 60485
    Data columns (total 8 columns):
     #   Column            Non-Null Count  Dtype
    ---  ------            --------------  -----
     0   arxiv_url         60486 non-null  str  
     1   published         60486 non-null  str  
     2   updated           60486 non-null  str  
     3   title             60486 non-null  str  
     4   abstract          60486 non-null  str  
     5   authors           60486 non-null  str  
     6   primary_category  60486 non-null  str  
     7   categories        60486 non-null  str  
    dtypes: str(8)
    memory usage: 91.1 MB

``` python
papers_raw.isna().sum()
```

    arxiv_url           0
    published           0
    updated             0
    title               0
    abstract            0
    authors             0
    primary_category    0
    categories          0
    dtype: int64

Every column is stored as text, including the two dates, and nothing is
missing. Next, how many distinct values each column has:

``` python
papers_raw.nunique()
```

    arxiv_url           60486
    published           60458
    updated             60463
    title               60465
    abstract            60473
    authors             56709
    primary_category       90
    categories           2240
    dtype: int64

`arxiv_url` is unique on every row, so no paper was downloaded twice.
Some example values of the columns I will need to work with:

``` python
papers_raw[["arxiv_url", "published", "authors", "categories"]].head(3)
```

<div>

|  | arxiv_url | published | authors | categories |
|----|----|----|----|----|
| 0 | http://arxiv.org/abs/1801.00385v2 | 2018-01-01T03:19:01Z | Ruta Desai; Beichen Li; Ye Yuan; Stelian Coros | cs.RO |
| 1 | http://arxiv.org/abs/1801.00527v3 | 2018-01-01T23:41:50Z | Matthew K. Gelber; Greg Hurst; Rohit Bhargava | cs.CE cs.CC cs.DS cs.RO |
| 2 | http://arxiv.org/abs/1801.00600v3 | 2018-01-02T10:35:05Z | Hesham M. Eraqi; Jens Honer; Sebastian Zuther | cs.RO |

</div>

How many papers come in each month? An empty or tiny month would mean a
download went wrong.

``` python
papers_per_month = papers_raw.groupby(papers_raw["published"].str[:7]).size()
papers_per_month.describe().round(0)
```

    count     107.0
    mean      565.0
    std       423.0
    min        95.0
    25%       277.0
    50%       425.0
    75%       719.0
    max      2247.0
    dtype: float64

``` python
papers_raw["primary_category"].value_counts().head(8)
```

    primary_category
    cs.RO      45953
    cs.CV       6079
    cs.LG       2571
    eess.SY     1382
    cs.AI       1346
    cs.HC        672
    cs.MA        353
    math.OC      293
    Name: count, dtype: int64

Not every paper has robotics as its main category. Some are cross-listed
from computer vision, machine learning and other fields, but they still
carry the cs.RO tag.

### Potential Issues

**1. Dealing with potntial line breaks and extra spaces in the text.** I
count them in the titles and in the abstracts:

``` python
for col in ["title", "abstract"]:
    has_break = papers_raw[col].str.contains("\n")
    has_double_space = papers_raw[col].str.contains("  ")
    print(f"{col:<9} line breaks: {has_break.sum():>5}   double spaces: {has_double_space.sum():>5}")
```

    title     line breaks:     0   double spaces:     0
    abstract  line breaks:  1632   double spaces:  1646

The titles are clean, but some abstracts have line breaks and double
spaces in the middle.

**2. The id is a URL with a version number on the end.** I want the bare
id (`2506.01844`), so that each paper has one id no matter which version
I downloaded. The version counts show that many papers are past version
1:

``` python
papers_raw["arxiv_url"].str.extract(r"v(\d+)$")[0].value_counts().head()
```

    0
    1    38051
    2    15179
    3     4998
    4     1546
    5      463
    Name: count, dtype: int64

**3. Dates are strings** (see `info()` above), so I cannot group by
month or year yet.

**4. Authors are one long string**, separated by semicolons (see the
example values above), so the number of authors is not a column yet.

### Clean

``` python
papers = papers_raw.copy()

for col in ["title", "abstract"]:
    papers[col] = papers[col].str.replace(r"\s+", " ", regex=True).str.strip()

papers["arxiv_id"] = papers["arxiv_url"].str.extract(r"abs/(.+?)(?:v\d+)?$")[0]
papers["version"] = papers["arxiv_url"].str.extract(r"v(\d+)$")[0].astype(float)

papers["published"] = pd.to_datetime(papers["published"], utc=True).dt.tz_localize(None)
papers["updated"] = pd.to_datetime(papers["updated"], utc=True).dt.tz_localize(None)
papers["month"] = papers["published"].dt.to_period("M").dt.to_timestamp()
papers["year"] = papers["published"].dt.year

papers["n_authors"] = papers["authors"].str.count(";") + 1
papers["is_primary_robotics"] = papers["primary_category"] == "cs.RO"
papers["n_categories"] = papers["categories"].str.split().str.len()

# Without the version, two rows could still be the same paper. Check before dropping.
print("duplicate ids:", papers.duplicated("arxiv_id").sum())
papers = papers.drop_duplicates("arxiv_id").reset_index(drop=True)
```

    duplicate ids: 0

Checking that each fix worked:

``` python
print("abstracts with line breaks left:", papers["abstract"].str.contains("\n").sum())
print("ids still holding a version:", papers["arxiv_id"].str.contains(r"v\d+$").sum())
print(papers[["published", "updated", "month"]].dtypes)
papers[["arxiv_id", "published", "title", "n_authors", "primary_category"]].head()
```

    abstracts with line breaks left: 0
    ids still holding a version: 0
    published    datetime64[us]
    updated      datetime64[us]
    month        datetime64[us]
    dtype: object

<div>

|  | arxiv_id | published | title | n_authors | primary_category |
|----|----|----|----|----|----|
| 0 | 1801.00385 | 2018-01-01 03:19:01 | Interactive Co-Design of Form and Function for... | 4 | cs.RO |
| 1 | 1801.00527 | 2018-01-01 23:41:50 | Freeform Assembly Planning | 3 | cs.CE |
| 2 | 1801.00600 | 2018-01-02 10:35:05 | Static Free Space Detection with Laser Scanner... | 3 | cs.RO |
| 3 | 1801.00618 | 2018-01-02 11:55:51 | Input to State Stability of Bipedal Walking Ro... | 3 | math.OC |
| 4 | 1801.00680 | 2018-01-02 15:15:35 | Sampling-Based Methods for Factored Task and M... | 3 | cs.RO |

</div>

``` python
papers.describe(include="all").T[["count", "unique", "top", "mean", "min", "max"]]
```

<div>

|  | count | unique | top | mean | min | max |
|----|----|----|----|----|----|----|
| arxiv_url | 60486 | 60486 | http://arxiv.org/abs/1801.00385v2 | NaN | NaN | NaN |
| published | 60486 | NaN | NaN | 2024-01-11 04:42:43.445640 | 2018-01-01 03:19:01 | 2026-11-30 23:35:12 |
| updated | 60486 | NaN | NaN | 2024-03-21 17:54:57.123135 | 2018-01-02 11:55:51 | 2026-12-03 18:25:41 |
| title | 60486 | 60465 | Leveraging Experience in Lazy Search | NaN | NaN | NaN |
| abstract | 60486 | 60473 | This paper addresses the design and applicatio... | NaN | NaN | NaN |
| authors | 60486 | 56709 | Andreas Mueller | NaN | NaN | NaN |
| primary_category | 60486 | 90 | cs.RO | NaN | NaN | NaN |
| categories | 60486 | 2240 | cs.RO | NaN | NaN | NaN |
| arxiv_id | 60486 | 60486 | 1801.00385 | NaN | NaN | NaN |
| version | 60486.0 | NaN | NaN | 1.547251 | 1.0 | 14.0 |
| month | 60486 | NaN | NaN | 2023-12-27 00:14:24.199980 | 2018-01-01 00:00:00 | 2026-11-01 00:00:00 |
| year | 60486.0 | NaN | NaN | 2023.5021 | 2018.0 | 2026.0 |
| n_authors | 60486.0 | NaN | NaN | 5.096882 | 1.0 | 296.0 |
| is_primary_robotics | 60486 | 2 | True | NaN | NaN | NaN |
| n_categories | 60486.0 | NaN | NaN | 1.928893 | 1.0 | 7.0 |

</div>

### Tag each paper with topics

arXiv does not label subfields inside robotics, so I make my own labels
with regular expressions on the title and abstract so we can break down
papers focused on various methods/techniques One paper can belong to
more than one topic.

``` python
topic_patterns = {
    "Humanoids & legged": r"humanoid|biped|legged|quadruped|locomotion|whole[- ]body",
    "Manipulation": r"manipulat|grasp|dexter|pick[- ]and[- ]place|end[- ]effector",
    "Robot learning": (r"reinforcement learning|imitation learning|vision[- ]language[- ]action|\bvlas?\b"
                       r"|foundation model|diffusion polic|behaviou?r cloning|learning from demonstration"
                       r"|sim[- ]to[- ]real|\brl\b"),
    "Language models": r"large language model|\bllms?\b|vision[- ]language model|\bvlms?\b|\bgpt",
    "Autonomous driving": r"autonomous driving|self[- ]driving|autonomous vehicle|driver assistance|\badas\b",
    "Drones": r"\bdrones?\b|\buavs?\b|quadrotor|multirotor|aerial robot|unmanned aerial",
    "Navigation & SLAM": r"\bslam\b|localization|navigation|path planning|motion planning|odometry",
    "Controls": (r"model predictive control|\bmpc\b|optimal control|feedback control|control theory"
                 r"|controls? engineer|control systems?"),
    "Medical": r"surgical|surgery|medical robot|rehabilitation|exoskeleton|prosthe",
}


def tag_topics(text):
    """Return a True/False dataframe with one column per topic."""
    text = text.fillna("")
    return pd.DataFrame({topic: text.str.contains(pattern, case=False, regex=True)
                         for topic, pattern in topic_patterns.items()})


paper_topics = tag_topics(papers["title"] + " " + papers["abstract"])
papers = pd.concat([papers, paper_topics], axis=1)

print("share of papers with at least one topic:", round(paper_topics.any(axis=1).mean(), 3))
paper_topics.mean().sort_values(ascending=False).round(3)
```

    share of papers with at least one topic: 0.767

    Navigation & SLAM     0.257
    Manipulation          0.249
    Robot learning        0.240
    Humanoids & legged    0.099
    Autonomous driving    0.094
    Drones                0.079
    Language models       0.076
    Controls              0.067
    Medical               0.029
    dtype: float64

Quick check to see if the tags look sensible:

``` python
pd.set_option("display.max_colwidth", 120)
for topic in ["Humanoids & legged", "Robot learning", "Controls"]:
    print(topic)
    print(papers.loc[papers[topic], "title"].sample(5, random_state=1).to_string(index=False))
    print()
```

    Humanoids & legged
                 A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control
                                                       Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots
    HINT-VLM: Humanoid Interactive Navigation over Rough Terrain with Embodiment-Grounded Vision-Language Model
                            Plausible Future, Wrong Choice: Steering World-Action Models toward Intended Future
                                                         Toward Efficient and Robust Biped Walking Optimization

    Robot learning
    Agent-Temporal Credit Assignment for Optimal Policy Preservation in Sparse Multi-Agent Reinforcement Learning
                               Hierarchical Vision Language Action Model Using Success and Failure Demonstrations
                                          PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies
                                         TC-IDM: Grounding Video Generation for Executable Zero-shot Robot Motion
                  DualVLA: Building a Generalizable Embodied Agent via Partial Decoupling of Reasoning and Action

    Controls
                         Visual Grounding in Zero-Shot Vision-Language Control
           Towards on-sky adaptive optics control using reinforcement learning
                         Robust walking based on MPC with viability guarantees
    Multi-Agent Reinforcement Learning for Pragmatic Communication and Control
                   MPC for Humanoid Gait Generation: Stability and Feasibility

Saving the cleaned and topic-tagged papers to a CSV, so they can be
reused without downloading or cleaning again:

``` python
papers.to_csv(f"{data_dir}/papers_clean.csv", index=False)
print(papers.shape)
```

    (60486, 24)

### Question 1: Which subfields are growing fastest?

First the overall volume of robotics papers.

``` python
monthly_total = papers.groupby("month").size().rename("papers").reset_index()

fig, ax = plt.subplots(figsize=(9, 4))
sns.lineplot(data=monthly_total, x="month", y="papers", ax=ax)
ax.set(title="Robotics (cs.RO) papers submitted to arXiv per month", xlabel="", ylabel="Papers")
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-19-output-1.png)

To count by topic, I melt the wide True/False columns into a long table
with one row per paper and topic, then group.

``` python
topic_long = (
    papers.melt(id_vars=["arxiv_id", "month", "year"], value_vars=list(topic_patterns),
                var_name="topic", value_name="has_topic")
    .query("has_topic")
    .drop(columns="has_topic")
)

topic_month = topic_long.groupby(["month", "topic"]).size().rename("papers").reset_index()
topic_month = topic_month.merge(monthly_total.rename(columns={"papers": "all_papers"}), on="month")
topic_month["share"] = topic_month["papers"] / topic_month["all_papers"]

# Monthly counts are jumpy, so smooth with a 6 month rolling average inside each topic
topic_month = topic_month.sort_values(["topic", "month"])
topic_month["share_smooth"] = (
    topic_month.groupby("topic")["share"].transform(lambda s: s.rolling(6, min_periods=1).mean())
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=topic_month, x="month", y="share_smooth", hue="topic", ax=ax)
ax.set(title="Share of robotics papers mentioning each topic (6 month average)",
       xlabel="", ylabel="Share of cs.RO papers")
ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-20-output-1.png)

A table of counts by year, and growth from the first full year to the
last one. 2026 is missing December, so I compare shares and not raw
counts.

``` python
# fill_value=0 because a topic can have no papers at all in a year (e.g., language models in 2018)
topic_year = topic_long.pivot_table(index="topic", columns="year", values="arxiv_id", aggfunc="count",
                                    fill_value=0)
year_totals = papers.groupby("year").size()
topic_year_share = topic_year.div(year_totals, axis=1)

growth = pd.DataFrame({
    "papers_first_year": topic_year.iloc[:, 0],
    "papers_last_year": topic_year.iloc[:, -1],
    "share_first_year": topic_year_share.iloc[:, 0],
    "share_last_year": topic_year_share.iloc[:, -1],
})
growth["share_change_pts"] = (growth["share_last_year"] - growth["share_first_year"]) * 100
growth["count_multiple"] = growth["papers_last_year"] / growth["papers_first_year"].replace(0, np.nan)
growth.sort_values("share_change_pts", ascending=False).round(3)
```

<div>

|  | papers_first_year | papers_last_year | share_first_year | share_last_year | share_change_pts | count_multiple |
|----|----|----|----|----|----|----|
| topic |  |  |  |  |  |  |
| Robot learning | 241 | 5320 | 0.131 | 0.334 | 20.321 | 22.075 |
| Manipulation | 349 | 5427 | 0.189 | 0.341 | 15.130 | 15.550 |
| Language models | 0 | 2106 | 0.000 | 0.132 | 13.224 | NaN |
| Humanoids & legged | 173 | 2044 | 0.094 | 0.128 | 3.442 | 11.815 |
| Medical | 49 | 392 | 0.027 | 0.025 | -0.199 | 8.000 |
| Drones | 143 | 1068 | 0.078 | 0.067 | -1.057 | 7.469 |
| Controls | 118 | 841 | 0.064 | 0.053 | -1.125 | 7.127 |
| Autonomous driving | 156 | 977 | 0.085 | 0.061 | -2.334 | 6.263 |
| Navigation & SLAM | 530 | 3579 | 0.288 | 0.225 | -6.300 | 6.753 |

</div>

When did humanoids take off? I look at the year over year change in
monthly humanoid paper counts.

``` python
humanoid = topic_month[topic_month["topic"] == "Humanoids & legged"].set_index("month")["papers"]
humanoid_yoy = (humanoid / humanoid.shift(12) - 1).rolling(3).mean()

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
humanoid.plot(ax=axes[0])
axes[0].set(title="Humanoid & legged papers per month", ylabel="Papers")
humanoid_yoy.plot(ax=axes[1], color="darkorange")
axes[1].axhline(0, color="gray", linewidth=1)
axes[1].set(title="Growth vs. same month a year earlier (3 month average)", ylabel="Growth", xlabel="")
plt.tight_layout()
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-22-output-1.png)

The same growth numbers as a table, so I can read off exact values
instead of from the chart:

``` python
humanoid_share_by_year = papers.groupby("year")["Humanoids & legged"].mean().rename("share_of_papers")
print(humanoid_share_by_year.round(3).to_string())
print()
recent_yoy = humanoid_yoy["2023":]
# one row per year, one column per month
recent_yoy.groupby([recent_yoy.index.year, recent_yoy.index.month]).first().unstack().round(2)
```

    year
    2018    0.094
    2019    0.076
    2020    0.072
    2021    0.075
    2022    0.085
    2023    0.084
    2024    0.092
    2025    0.107
    2026    0.128

<div>

| month | 1    | 2    | 3    | 4    | 5    | 6    | 7    | 8    | 9    | 10   | 11   | 12   |
|-------|------|------|------|------|------|------|------|------|------|------|------|------|
| month |      |      |      |      |      |      |      |      |      |      |      |      |
| 2023  | 0.21 | 0.10 | 0.08 | 0.19 | 0.22 | 0.36 | 0.36 | 0.53 | 0.36 | 0.35 | 0.31 | 0.43 |
| 2024  | 0.50 | 0.49 | 0.45 | 0.51 | 0.34 | 0.33 | 0.28 | 0.23 | 0.31 | 0.33 | 0.50 | 0.47 |
| 2025  | 0.41 | 0.51 | 0.40 | 0.40 | 0.62 | 0.84 | 0.78 | 0.81 | 0.57 | 0.68 | 0.28 | 0.31 |
| 2026  | 0.36 | 0.52 | 0.68 | 0.67 | 0.45 | 0.63 | 0.63 | 0.68 | 0.72 | 1.10 | 1.68 | NaN  |

</div>

**Analysis:** Robotics research on arXiv has grown substantially, from
1,842 papers in 2018 to 15,926 in the first eleven months of 2026.
Within that growth, the composition of the field has shifted toward
learning-based methods. The share of papers mentioning robot learning
rose from 13.1% to 33.4%, and manipulation rose from 18.9% to 34.1%.
Language models were absent from robotics papers in 2018 and now appear
in 13.2% of them. In contrast, navigation and SLAM, which was the
largest topic in 2018 at 28.8%, fell to 22.5%, although its raw paper
count still grew nearly sevenfold. Interestingly, the humanoid trend is
more recent than I expected. The humanoid and legged share actually
declined from 9.4% in 2018 to 7.2% in 2020 and did not pass its 2018
level until 2025. Year-over-year growth in humanoid papers accelerated
from roughly 20% in early 2023 to between 60% and 84% in mid-2025, which
suggests that the takeoff began in mid-2023 and that most of the gain in
share occurred in 2025 and 2026. The largest growth rates, in October
and November 2026, rest on only a few months of data and should be
interpreted with caution.

### Question 2: Inside robot learning

“Robot learning” is the fastest growing topic, but it lumps together
very different methods. Here I split it up with a second dictionary of
regular expressions, in the same style as the topics. These columns are
kept separate from the topic columns, so nothing in Question 1 changes.

#### The “agent” problem

I also want to measure AI agents (language model agents that plan for or
control a robot). The obvious search, the word “agent”, does not work in
robotics. “Agent” has long meant one robot in a multi-robot system, or
the learner in reinforcement learning:

``` python
paper_text = papers["title"] + " " + papers["abstract"]
agent_check = pd.DataFrame({
    "the word agent": paper_text.str.contains(r"\bagents?\b", case=False),
    "multi-agent": paper_text.str.contains(r"multi[- ]agent", case=False),
    "agent + reinforcement learning": (paper_text.str.contains(r"\bagents?\b", case=False)
                                       & paper_text.str.contains(r"reinforcement learning|\brl\b", case=False)),
    "agentic": paper_text.str.contains(r"\bagentic\b", case=False),
    "agent + LLM / VLM": (paper_text.str.contains(r"\bagents?\b|\bagentic\b", case=False)
                          & paper_text.str.contains(r"large language model|\bllms?\b|vision[- ]language model"
                                                    r"|\bvlms?\b|foundation model", case=False)),
})
(agent_check.groupby(papers["year"]).mean() * 100).round(1).T
```

<div>

| year                           | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|--------------------------------|------|------|------|------|------|------|------|------|------|
| the word agent                 | 11.5 | 13.4 | 13.9 | 14.6 | 15.8 | 15.2 | 14.3 | 15.4 | 14.8 |
| multi-agent                    | 1.6  | 2.5  | 3.1  | 3.4  | 3.7  | 4.2  | 3.7  | 4.3  | 3.5  |
| agent + reinforcement learning | 4.1  | 4.9  | 5.6  | 5.8  | 6.4  | 5.6  | 4.6  | 4.7  | 2.9  |
| agentic                        | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.5  | 2.3  |
| agent + LLM / VLM              | 0.0  | 0.0  | 0.0  | 0.0  | 0.2  | 1.2  | 2.6  | 4.0  | 4.6  |

</div>

The plain word “agent” has been in 13% to 16% of papers every year since
2019, and “multi-agent” has stayed around 3% to 4% since 2020. Neither
shows a recent jump. The new kind of agent only shows up when “agent”
appears together with a language model, or as the new word “agentic”. So
the agent measure below uses those specific phrases.

#### Methods

``` python
method_patterns = {
    "Reinforcement learning": r"reinforcement learning|\brl\b|policy gradient|\bppo\b|q-learning",
    "Imitation learning": (r"imitation learning|behaviou?r(?:al)? cloning|learning from demonstrations?"
                           r"|human demonstrations?"),
    "Diffusion / flow policies": r"diffusion polic|diffusion-based polic|flow matching|flow-matching polic",
    "Vision-language-action": r"vision[- ]language[- ]action|\bvlas?\b",
    "World models": r"world models?|world[- ]action model|video prediction model|video generation model",
    "LLM / VLM reasoning": r"large language model|\bllms?\b|vision[- ]language model|\bvlms?\b",
    "Sim-to-real": r"sim[- ]?to[- ]?real|sim2real|domain randomi[sz]ation",
    "Zero / few / one-shot": r"zero[- ]shot|few[- ]shot|one[- ]shot",
    "Self-supervised": r"self[- ]supervised",
    "AI agents": (r"\bagentic\b|embodied agents?|(?:llm|vlm|language model|foundation model)[- ](?:based )?agents?"
                  r"|(?:llm|large language model|vlm)s?[- ](?:based )?(?:planner|task planning)"),
}

methods = pd.DataFrame({method: paper_text.str.contains(pattern, case=False, regex=True)
                        for method, pattern in method_patterns.items()})
methods.sum().sort_values(ascending=False).rename("papers")
```

    Reinforcement learning       8641
    LLM / VLM reasoning          4416
    Imitation learning           3489
    Zero / few / one-shot        2861
    Vision-language-action       2718
    Sim-to-real                  1922
    World models                 1916
    AI agents                    1279
    Diffusion / flow policies    1018
    Self-supervised              1001
    Name: papers, dtype: int64

Spot check on the titles:

``` python
recent = papers["year"] >= 2025
for method in method_patterns:
    print(method)
    print(papers.loc[methods[method] & recent, "title"].sample(3, random_state=2).to_string(index=False))
    print()
```

    Reinforcement learning
                                                                       RVN-Bench: A Benchmark for Reactive Visual Navigation
    Teaching a Robot Dog New Tricks: Diverse Quadruped Skills via Combined Reinforcement and Imitation Learning with Adve...
                                             Simple Models, Real Swimming: Digital Twins for Tendon-Driven Underwater Robots

    Imitation learning
                                            DemoDiffusion: One-Shot Human Imitation using pre-trained Diffusion Policy
    BT-TL-DMPs: A Novel Robot TAMP Framework Combining Behavior Tree, Temporal Logic and Dynamical Movement Primitives
                                     Self-Repairing Recurrent Ensembles for Real-Time Recovery from Distribution Shift

    Diffusion / flow policies
                                                                                  Flow Policy Gradients for Robot Control
    Action ControlNet: A Lightweight Delay-Aware Adapter for Smooth Asynchronous Control in Vision-Language-Action Models
                                                   ResWAM: Learning What Changes, Not What Stays, for World-Action Models

    Vision-language-action
                               Translation as a Bridging Action: Transferring Manipulation Skills from Humans to Robots
                 KODA: Kinematics--Observation Data Alignment for Humanoid Learning from Human Egocentric Demonstration
    VLAFlow: A Unified Training Framework for Vision-Language-Action Models via Co-training and Future Latent Alignment

    World models
             Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning
    Real-World Robot Control by Deep Active Inference With a Temporally Hierarchical World Model
                       PiL-World: A Chunk-Wise World Model for VLA Policy-in-the-Loop Evaluation

    LLM / VLM reasoning
    VLM-SFD: VLM-Assisted Siamese Flow Diffusion Framework for Dual-Arm Cooperative Manipulation
                         BeliefMapNav: 3D Voxel-Based Belief Map for Zero-Shot Object Navigation
                Embodied Spatial Intelligence: from Implicit Scene Modeling to Spatial Reasoning

    Sim-to-real
                           Learning Whole-Body Control for a Salamander Robot
      Action-Aligned Latent Planning for Versatile Humanoid Loco-Manipulation
    SimScale: Agentic Simulation Data Scaling for Sim-to-Real Policy Learning

    Zero / few / one-shot
                                        DexFormer: Cross-Embodied Dexterous Manipulation via History-Conditioned Transformer
                               Bundled Contact Gradients: Stabilizing Differentiable Simulation for Deployable Dynamic Tasks
    Deep Reinforcement Learning-Enhanced Event-Triggered Data-Driven Predictive Control for a 3D Cable-Driven Soft Roboti...

    Self-supervised
    Unicorn: A Universal and Collaborative Reinforcement Learning Approach Towards Generalizable Network-Wide Traffic Sig...
       Flow-Opt: Scalable Centralized Multi-Robot Trajectory Optimization with Flow Matching and Differentiable Optimization
                     Spatiotemporal Contrastive Learning for Cross-View Video Localization in Unstructured Off-road Terrains

    AI agents
                                  Hierarchical Planning for Complex Tasks with Knowledge Graph-RAG and Symbolic Verification
    BioProVLA-Agent: An Affordable, Protocol-Driven, Vision-Enhanced VLA-Enabled Embodied Multi-Agent System with Closed-...
                                                 AstroMemBench: A Benchmark for Memory Systems in Embodied Spacecraft Agents

``` python
methods_by_year = (methods.groupby(papers["year"]).mean() * 100).round(1)
methods_by_year.T
```

<div>

| year                      | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---------------------------|------|------|------|------|------|------|------|------|------|
| Reinforcement learning    | 11.0 | 14.2 | 15.4 | 14.6 | 15.2 | 15.0 | 13.6 | 15.2 | 13.5 |
| Imitation learning        | 3.7  | 4.4  | 4.2  | 4.1  | 4.6  | 4.3  | 6.0  | 7.6  | 6.8  |
| Diffusion / flow policies | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.1  | 1.1  | 2.8  | 3.9  |
| Vision-language-action    | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.1  | 0.6  | 4.8  | 13.5 |
| World models              | 0.3  | 0.2  | 0.3  | 0.3  | 0.6  | 0.9  | 1.1  | 2.7  | 8.9  |
| LLM / VLM reasoning       | 0.0  | 0.0  | 0.1  | 0.0  | 0.4  | 4.0  | 8.6  | 12.9 | 12.6 |
| Sim-to-real               | 0.8  | 1.9  | 1.9  | 2.0  | 2.5  | 2.6  | 2.9  | 4.2  | 4.3  |
| Zero / few / one-shot     | 1.2  | 1.2  | 1.2  | 1.5  | 2.1  | 3.3  | 4.7  | 6.1  | 8.2  |
| Self-supervised           | 1.5  | 1.6  | 2.1  | 2.0  | 2.1  | 2.0  | 1.7  | 1.5  | 1.3  |
| AI agents                 | 0.2  | 0.2  | 0.1  | 0.4  | 0.7  | 0.9  | 1.7  | 2.5  | 4.7  |

</div>

``` python
main_methods = ["Reinforcement learning", "Imitation learning", "Vision-language-action", "World models",
                "LLM / VLM reasoning", "Diffusion / flow policies", "AI agents"]
methods_long = methods_by_year[main_methods].reset_index().melt(id_vars="year", var_name="method",
                                                                value_name="share")

fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=methods_long, x="year", y="share", hue="method", marker="o", ax=ax)
ax.set(title="Share of robotics papers mentioning each learning method", xlabel="",
       ylabel="Percent of cs.RO papers")
ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-28-output-1.png)

And as paper counts for the last two years, since some of these shares
rest on a few hundred papers:

``` python
methods.groupby(papers["year"]).sum().loc[[2024, 2025, 2026]].T
```

<div>

| year                      | 2024 | 2025 | 2026 |
|---------------------------|------|------|------|
| Reinforcement learning    | 1180 | 1605 | 2145 |
| Imitation learning        | 523  | 808  | 1076 |
| Diffusion / flow policies | 94   | 292  | 622  |
| Vision-language-action    | 52   | 503  | 2157 |
| World models              | 99   | 283  | 1410 |
| LLM / VLM reasoning       | 745  | 1363 | 2013 |
| Sim-to-real               | 253  | 444  | 681  |
| Zero / few / one-shot     | 408  | 645  | 1298 |
| Self-supervised           | 147  | 156  | 203  |
| AI agents                 | 143  | 260  | 743  |

</div>

The growth in robot learning is not one trend but a sequence of distinct
methods arriving one after another. Reinforcement learning is the
established method, and its share has remained between 13.5% and 15.4%
of robotics papers since 2020. Language model and vision-language model
reasoning was nearly absent through 2022 (0.4%), rose to 4.0% in 2023,
and reached 12.9% in 2025 before leveling off at 12.6% in 2026.
Diffusion and flow policies followed in 2024, and vision-language-action
models followed in 2025, rising from 0.6% of papers in 2024 to 13.5% in
2026. Vision-language-action models are now mentioned in as many papers
as reinforcement learning (2,157 versus 2,145 in 2026). World models are
the most recent to grow, from 2.7% in 2025 to 8.9% in 2026. Importantly,
reinforcement learning has not declined as these methods arrived. Its
paper count nearly doubled between 2024 and 2026, which suggests that
the newer methods are being added on top of existing work rather tha
replacing it.

The search for AI agents required more care. The word “agent” appears in
roughly 15% of robotics papers in every year since 2022, with no trend,
because it has long referred to multi-agent systems and to the agent in
reinforcement learning. However, the specific phrases that describe
language-model-based agents show a clear rise, from 0.7% in 2022 to 4.7%
in 2026, and the word “agentic” appears in only five papers before 2025
and in 363 in 2026. These shares are based on keyword matches, and a
paper that mentions a method is not necessarily using it, so they are
best interpreted as a measure of attention. I would expect the “agentic”
share to rise in subsequent years, as AI foundation models somewhat
proficient in robotic manipulation have only recently emerged (Astra &
Fable in particular)

#### How methods combine

One paper can mention several methods. For papers in 2026, each row
shows the share of papers mentioning that method that also mention the
method in each column:

``` python
latest = methods[papers["year"] == 2026]
overlap = pd.DataFrame({row: latest.loc[latest[row]].mean() for row in method_patterns}).T * 100

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(overlap.round(0), annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax)
ax.set(title="2026: % of papers mentioning the row method that also mention the column method",
       xlabel="", ylabel="")
plt.xticks(rotation=35, ha="right")
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-30-output-1.png)

“Zero / few / one-shot” mixes three different claims. Split by year:

``` python
shots = pd.DataFrame({
    "zero-shot": paper_text.str.contains(r"zero[- ]shot", case=False),
    "few-shot": paper_text.str.contains(r"few[- ]shot", case=False),
    "one-shot": paper_text.str.contains(r"one[- ]shot", case=False),
})
(shots.groupby(papers["year"]).mean() * 100).round(1).T
```

<div>

| year      | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|-----------|------|------|------|------|------|------|------|------|------|
| zero-shot | 0.4  | 0.6  | 0.6  | 1.0  | 1.2  | 2.3  | 3.8  | 5.0  | 7.2  |
| few-shot  | 0.2  | 0.0  | 0.3  | 0.4  | 0.5  | 0.7  | 0.8  | 0.8  | 0.7  |
| one-shot  | 0.5  | 0.6  | 0.4  | 0.2  | 0.5  | 0.4  | 0.4  | 0.6  | 0.6  |

</div>

The methods are frequently combined, and the overlaps are consistent
with how the methods relate to one another. Of the 2026 papers that
mention vision-language-action models, 21% also mention language model
reasoning, 14% mention world models and 12% mention reinforcement
learning. Nearly half (49%) of AI agent papers also mention language
models, which is expected given that these agents are built on them.
Sim-to-real is most closely tied to reinforcement learning (46%), and
diffusion policies are most closely tied to imitation learning (24%).

The split of zero-shot, few-shot and one-shot learning was more
one-sided than I expected. Zero-shot rose from 0.4% of papers in 2018 to
7.2% in 2026, whereas few-shot and one-shot each remained below 1%
throughout. This suggests that the claim researchers now make is that a
model works on a new task with no examples at all, which is consistent
with the rise of large pretrained models. I would have thought one-shot
and few-shot were more prominent given that many private companies have
a stated goal of robots learning by example.

#### The intersection of learning research and humanoid research:

The share of humanoid and legged papers that also mention robot
learning, by year. To see whether this is special to humanoids or just
part of the general shift, I put manipulation, navigation and SLAM, and
all papers next to it:

``` python
learning_share = pd.DataFrame({
    topic: papers[papers[topic]].groupby("year")["Robot learning"].mean()
    for topic in ["Humanoids & legged", "Manipulation", "Navigation & SLAM"]
})
learning_share["All papers"] = papers.groupby("year")["Robot learning"].mean()
learning_share["Humanoid papers (count)"] = papers[papers["Humanoids & legged"]].groupby("year").size()
learning_share.round(3)
```

<div>

|  | Humanoids & legged | Manipulation | Navigation & SLAM | All papers | Humanoid papers (count) |
|----|----|----|----|----|----|
| year |  |  |  |  |  |
| 2018 | 0.168 | 0.158 | 0.136 | 0.131 | 173 |
| 2019 | 0.183 | 0.207 | 0.099 | 0.169 | 218 |
| 2020 | 0.223 | 0.243 | 0.146 | 0.177 | 287 |
| 2021 | 0.194 | 0.213 | 0.147 | 0.170 | 351 |
| 2022 | 0.227 | 0.226 | 0.134 | 0.179 | 445 |
| 2023 | 0.279 | 0.249 | 0.148 | 0.190 | 567 |
| 2024 | 0.295 | 0.296 | 0.150 | 0.208 | 796 |
| 2025 | 0.413 | 0.427 | 0.191 | 0.280 | 1133 |
| 2026 | 0.409 | 0.485 | 0.210 | 0.334 | 2044 |

</div>

``` python
fig, ax = plt.subplots(figsize=(9, 4.5))
learning_share.drop(columns="Humanoid papers (count)").plot(ax=ax, marker="o")
ax.set(title="Share of papers in each topic that also mention robot learning", xlabel="",
       ylabel="Share of papers")
ax.legend(title="")
plt.show()
```

![](robotics_arxiv_files/figure-commonmark/cell-33-output-1.png)

Which learning methods do the humanoid papers mention?

``` python
humanoid_methods = (methods[papers["Humanoids & legged"]]
                    .groupby(papers.loc[papers["Humanoids & legged"], "year"]).mean() * 100).round(1)
humanoid_methods.T
```

<div>

| year                      | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---------------------------|------|------|------|------|------|------|------|------|------|
| Reinforcement learning    | 16.2 | 16.5 | 21.3 | 17.9 | 21.1 | 24.9 | 23.5 | 32.2 | 28.5 |
| Imitation learning        | 1.7  | 4.1  | 2.1  | 3.1  | 3.1  | 4.6  | 7.2  | 7.7  | 7.8  |
| Diffusion / flow policies | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.2  | 0.9  | 2.2  | 3.2  |
| Vision-language-action    | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 0.2  | 0.6  | 2.0  | 6.8  |
| World models              | 0.6  | 0.0  | 0.3  | 0.3  | 0.4  | 0.7  | 1.0  | 2.1  | 5.6  |
| LLM / VLM reasoning       | 0.0  | 0.0  | 0.0  | 0.0  | 0.0  | 2.8  | 6.4  | 7.0  | 8.5  |
| Sim-to-real               | 2.3  | 3.7  | 3.1  | 4.0  | 6.3  | 3.9  | 6.3  | 10.4 | 9.5  |
| Zero / few / one-shot     | 1.2  | 1.4  | 1.0  | 0.6  | 3.4  | 3.0  | 5.2  | 7.2  | 10.2 |
| Self-supervised           | 0.6  | 0.0  | 0.7  | 0.9  | 0.7  | 1.2  | 1.0  | 0.7  | 1.1  |
| AI agents                 | 0.0  | 0.0  | 0.0  | 0.3  | 0.0  | 0.5  | 1.1  | 2.0  | 3.2  |

</div>

Humanoid research has become substantially more learning-based. The
share of humanoid and legged papers that also mention robot learning
rose from 16.8% in 2018 to 22.7% in 2022, and then to 41.3% in 2025 and
40.9% in 2026. However, the comparison with other topics shows that this
shift is not specific to humanoids. Manipulation papers moved from 15.8%
to 48.5% over the same period, which is a larger increase, and the share
across all robotics papers rose from 13.1% to 33.4%. Humanoid research
ran ahead of the field average from 2023 through 2025, but manipulation
caught up with it in 2024 and moved ahead in 2025 and 2026. Navigation
and SLAM changed far less, from 13.6% to 21.0%.

The methods also differ by topic. Learning in humanoid papers is
predominantly reinforcement learning (28.5% of humanoid papers in 2026)
and sim-to-real (9.5%), whereas vision-language-action models appear in
only 6.8% of humanoid papers compared to 13.5% of all robotics papers.
One potential interpretation is that the central problem in humanoid
research remains locomotion and whole-body control, which is typically
trained with reinforcement learning in simulation, while
vision-language-action models are applied mainly to manipulation.

#### How much do my topics cover?

A check on the keyword approach itself: the share of papers that match
none of my nine topics, by year.

``` python
no_topic = ~papers[list(topic_patterns)].any(axis=1)
no_topic.groupby(papers["year"]).mean().round(2).rename("share_with_no_topic")
```

    year
    2018    0.30
    2019    0.28
    2020    0.30
    2021    0.29
    2022    0.28
    2023    0.26
    2024    0.23
    2025    0.19
    2026    0.18
    Name: share_with_no_topic, dtype: float64

## Key Limitations

- **Topics are keyword matches.** A paper that says “unlike humanoid
  robots, our arm…” would still count as a humanoid paper. The tags are
  just rough approximates.
- **The topics fit recent papers better.** The share of papers matching
  none of my topics falls over time (see the coverage check above), so
  some of the rise in topic shares may come from my word lists fitting
  newer vocabulary better than older vocabulary, as I have only come to
  the field recently.
- **Mentions are not use.** This is a similar point to topics. A paper
  can mention a topic, but it might do so to compare a novel method
  against an old practice.
- **arXiv does not encompass all research.** It leans particularly
  toward machine learning heavy work. Industry labs and companies do not
  publish everything. Also, some particularly important papers (e.g.,
  Nature submissions) might never be posted on arXiv.

## Summary

In this project, I built a dataset of 60,486 robotics papers from arXiv
in order to see how robotics research has changed since 2018. I found
that robotics research has shifted strongly toward learning-based
methods since 2018, and that the growth in humanoid research is recent,
beginning in mid-2023 and accelerating through 2025 and 2026. I also
found that the growth in robot learning consists of a sequence of
methods, with language models arriving in 2023, diffusion policies in
2024, vision-language-action models in 2025, and world models in 2026,
while reinforcement learning has remained stable throughout. Humanoid
research has become more learning-based over the same period, although
this reflects a shift across most of robotics and is strongest in
manipulation. My topics are keyword matches, so these shares and
analyses are approximate. To further this work, I would create datasets
that look into robotics companies’ job postings (e.g., scrape
Greenhouse) and analyze the skills they hire for to evaluate whether the
research community direction matches the private sector. I would also
scrape GitHub and Hugging Face to determine which open source models
people download and how real-world usage compares to academic interests.
