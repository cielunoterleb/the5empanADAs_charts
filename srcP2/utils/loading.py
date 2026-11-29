"""Loading, parsing and caching of the Reddit Hyperlink Network (Kumar et al., WWW 2018).

The raw TSV files store 86 text features per post as one comma-separated string
(`PROPERTIES`). Keeping that string in memory is wasteful, so we parse it once
into float32 columns and cache the result as a Parquet file.
"""
from pathlib import Path
import numpy as np
import pandas as pd

N_FEATURES = 86  # length of the PROPERTIES vector (SNAP documentation)

# 0-indexed positions in PROPERTIES (SNAP order: 21 basic/VADER features, then 65 LIWC categories)
BASIC = {"n_chars": 0, "n_words": 7}
VADER = {"VADER_pos": 18, "VADER_neg": 19, "VADER_compound": 20}
LIWC_NAMES = [
    "Funct", "Pronoun", "Ppron", "I", "We", "You", "SheHe", "They", "Ipron", "Article",
    "Verbs", "AuxVb", "Past", "Present", "Future", "Adverbs", "Prep", "Conj", "Negate",
    "Quant", "Number", "Swear", "Social", "Family", "Friends", "Humans", "Affect",
    "Posemo", "Negemo", "Anx", "Anger", "Sad", "CogMech", "Insight", "Cause", "Discrep",
    "Tentat", "Certain", "Inhib", "Incl", "Excl", "Percept", "See", "Hear", "Feel", "Bio",
    "Body", "Health", "Sexual", "Ingest", "Relativ", "Motion", "Space", "Time", "Work",
    "Achiev", "Leisure", "Home", "Money", "Relig", "Death", "Assent", "Dissent",
    "Nonflu", "Filler",
]
assert len(LIWC_NAMES) == 65
LIWC = {f"LIWC_{n}": 21 + i for i, n in enumerate(LIWC_NAMES)}
FEATURES = {**BASIC, **VADER, **LIWC}


def load_raw(path, kind):
    """Read one raw TSV (title or body variant) and tag it with `kind`."""
    df = pd.read_csv(path, sep="\t", parse_dates=["TIMESTAMP"])
    df["LINK_SENTIMENT"] = df["LINK_SENTIMENT"].astype("int8")
    df["kind"] = kind
    return df


def parse_properties(props, columns=None, chunk=50_000):
    """Parse the PROPERTIES strings into a float32 DataFrame (chunked to bound memory)."""
    names = list(FEATURES) if columns is None else list(columns)
    idx = [FEATURES[c] for c in names]
    out = np.empty((len(props), len(idx)), dtype=np.float32)
    for s in range(0, len(props), chunk):
        flat = ",".join(props.iloc[s:s + chunk]).split(",")
        arr = np.asarray(flat, dtype=np.float32).reshape(-1, N_FEATURES)  # fails loudly if a row is malformed
        out[s:s + chunk] = arr[:, idx]
    return pd.DataFrame(out, columns=names)






def build_dataset(raw_dir="data"):
    """Build the analysis table from the two raw Reddit Hyperlink Network files.

    The dataset ships as two TSV files, one for hyperlinks found in post *titles*
    and one for hyperlinks found in post *bodies*. Each row is one hyperlink from
    a source subreddit to a target subreddit. The text of the post is described by
    86 numeric features (VADER sentiment, LIWC categories, length, ...), stored as
    a single comma-separated string in the `PROPERTIES` column.

    This function:
      1. reads both files and tags each row with its origin (`kind` = "title" / "body");
      2. replaces the `PROPERTIES` string with proper float32 columns
         (one column per feature, named as in `FEATURES`);
      3. stacks the two files into one table, sorted chronologically;
      4. stores the repetitive text columns as `category` to save memory.

    Parameters
    ----------
    raw_dir : str or Path
        Folder containing `soc-redditHyperlinks-title.tsv` and
        `soc-redditHyperlinks-body.tsv`.

    Returns
    -------
    pandas.DataFrame
        One row per hyperlink (title + body files together). Columns:
        SOURCE_SUBREDDIT, TARGET_SUBREDDIT, POST_ID, TIMESTAMP, LINK_SENTIMENT
        (+1 / -1), kind, and the parsed numeric features (n_chars, n_words,
        VADER_*, LIWC_*).

    Notes
    -----
    - A post containing several links appears on several rows, all sharing the same
      text features. For analyses of text scores, deduplicate on (POST_ID, kind).
    - Parsing the full dataset takes only a few seconds, so no caching is needed.
    """
    frames = []  # will hold one DataFrame per file (title, body)

    for kind in ("title", "body"):
        # 1. Read one raw file; `load_raw` parses timestamps, casts LINK_SENTIMENT to int8
        #    and adds the `kind` column so we can tell title links from body links later.
        df = load_raw(Path(raw_dir) / f"soc-redditHyperlinks-{kind}.tsv", kind)

        # 2. Turn the 86-value PROPERTIES string of every row into numeric columns.
        #    The parsing is done in chunks inside `parse_properties` to limit memory use.
        feats = parse_properties(df["PROPERTIES"])

        # 3. Replace the (heavy) PROPERTIES string by the parsed columns.
        #    reset_index(drop=True) makes both parts share the same 0..n-1 index,
        #    otherwise concat(axis=1) could misalign the rows.
        frames.append(pd.concat([df.drop(columns="PROPERTIES").reset_index(drop=True), feats], axis=1))

    # 4. Stack title and body hyperlinks into one table and order it by time,
    #    which is what every time-series analysis downstream expects.
    df = pd.concat(frames, ignore_index=True).sort_values("TIMESTAMP").reset_index(drop=True)

    # 5. Subreddit names and `kind` repeat many times: storing them as `category`
    #    keeps each distinct string once and uses integer codes per row.
    #    This reduces memory and speeds up groupby operations.
    for c in ("SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "kind"):
        df[c] = df[c].astype("category")

    return df