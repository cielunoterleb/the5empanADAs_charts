"""Load the Reddit Hyperlink Network (Kumar et al., WWW 2018).

Each raw row is one hyperlink from a source subreddit to a target subreddit. The text of the post is described by 86 numbers
(VADER sentiment, LIWC categories, length), stored as one comma-separated string (PROPERTIES). We parse them into columns.
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_FEATURES = 86          # length of the PROPERTIES vector (SNAP documentation)
LIWC_NAMES = [
    "Funct", "Pronoun", "Ppron", "I", "We", "You", "SheHe", "They", "Ipron", "Article", "Verbs", "AuxVb", "Past",
    "Present", "Future", "Adverbs", "Prep", "Conj", "Negate", "Quant", "Number", "Swear", "Social", "Family", "Friends",
    "Humans", "Affect", "Posemo", "Negemo", "Anx", "Anger", "Sad", "CogMech", "Insight", "Cause", "Discrep", "Tentat",
    "Certain", "Inhib", "Incl", "Excl", "Percept", "See", "Hear", "Feel", "Bio", "Body", "Health", "Sexual", "Ingest",
    "Relativ", "Motion", "Space", "Time", "Work", "Achiev", "Leisure", "Home", "Money", "Relig", "Death", "Assent",
    "Dissent", "Nonflu", "Filler",
]
# position of each feature in PROPERTIES: 21 basic / VADER features, then the 65 LIWC categories
FEATURES = {"n_chars": 0, "n_words": 7, "VADER_pos": 18, "VADER_neg": 19, "VADER_compound": 20,
            **{f"LIWC_{n}": 21 + i for i, n in enumerate(LIWC_NAMES)}}


def parse_properties(props, chunk=50_000):
    """The PROPERTIES strings as a float32 table, one column per feature (chunked to limit the memory)."""
    out = np.empty((len(props), len(FEATURES)), dtype=np.float32)
    idx = list(FEATURES.values())
    for s in range(0, len(props), chunk):
        flat = ",".join(props.iloc[s:s + chunk]).split(",")
        out[s:s + chunk] = np.asarray(flat, dtype=np.float32).reshape(-1, N_FEATURES)[:, idx]
    return pd.DataFrame(out, columns=list(FEATURES))


def build_dataset(raw_dir="data"):
    """One row per hyperlink, from the two raw files (links in post titles and in post bodies).

    Columns: SOURCE_SUBREDDIT, TARGET_SUBREDDIT, POST_ID, TIMESTAMP, LINK_SENTIMENT (+1 / -1), kind ("title" / "body"),
    and the features of FEATURES. A post with several links has several rows: deduplicate on (POST_ID, kind) to count posts.
    """
    frames = []
    for kind in ("title", "body"):
        df = pd.read_csv(Path(raw_dir) / f"soc-redditHyperlinks-{kind}.tsv", sep="\t", parse_dates=["TIMESTAMP"])
        df["LINK_SENTIMENT"] = df["LINK_SENTIMENT"].astype("int8")
        df["kind"] = kind
        frames.append(pd.concat([df.drop(columns="PROPERTIES"), parse_properties(df["PROPERTIES"])], axis=1))
    df = pd.concat(frames, ignore_index=True).sort_values("TIMESTAMP").reset_index(drop=True)
    for c in ("SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "kind"):          # repeated text: store as category (less memory)
        df[c] = df[c].astype("category")
    return df
