"""HuffPost articles (Kaggle "News Category Dataset") prepared for the same analysis as the Reddit posts.

The Reddit functions (controls, difference in differences, placebos) expect a table of "posts" with the columns
SOURCE_SUBREDDIT, TIMESTAMP and LIWC_*. For the newspaper we fill them like this:

    SOURCE_SUBREDDIT = the HuffPost section (POLITICS, SPORTS...), or the group name (e.g. "POKEMON") for the exposed articles
    TIMESTAMP        = publication date
    LIWC_*           = the 44 scores of the study, computed from the headline + the short description

    news  = add_scores(load_news("archive/News_Category_Dataset_v3.json"))
    posts = news_posts(news, EXPOSED_WORDS, "POKEMON")        # then use `posts` in find_controls, did_effects...

The scores are NOT the LIWC of the Reddit data (that dictionary is not free): they come from short word lists
(from newspaper_explorations.ipynb), so the LEVEL of a score is not comparable with Reddit. Compare CHANGES (effect_std).
"""

import re

import pandas as pd

# The word lists. A word ending with `*` matches every word that starts like it ("fear*" = fear, fears, fearful...).
WORDS = {
    "Swear": ['damn', 'hell', 'crap'],
    "Social": ['people', 'friend', 'family', 'child', 'parent', 'man', 'woman', 'player', 'team', 'coach', 'fan', 'public', 'citizen', 'group'],
    "Family": ['family', 'mother', 'father', 'sister', 'brother', 'son', 'daughter', 'parent', 'wife', 'husband'],
    "Friends": ['friend', 'pal', 'companion', 'mate', 'colleague'],
    "Humans": ['person', 'people', 'man', 'woman', 'child', 'player', 'fan', 'citizen'],
    "Affect": ['happy', 'sad', 'angry', 'love', 'hate', 'fear', 'joy', 'grief', 'excited', 'upset'],
    "Posemo": ['good', 'great', 'excellent', 'happy', 'love', 'best', 'wonderful', 'nice', 'win', 'success'],
    "Negemo": ['bad', 'terrible', 'awful', 'hate', 'sad', 'angry', 'worst', 'lose', 'loss', 'fail'],
    "Anx": ['nervous', 'anxious', 'fear', 'worry', 'scared', 'panic'],
    "Anger": ['angry', 'anger', 'furious', 'rage', 'hostile', 'fight'],
    "Sad": ['sad', 'grief', 'cry', 'sorrow', 'mourn', 'tragedy'],
    "CogMech": ['think', 'know', 'understand', 'realize', 'consider', 'believe', 'guess', 'reason'],
    "Insight": ['think', 'know', 'realize', 'understand', 'consider', 'discover'],
    "Cause": ['because', 'cause', 'effect', 'result', 'hence', 'therefore'],
    "Discrep": ['should', 'would', 'could', 'ought', 'supposed', 'instead'],
    "Tentat": ['maybe', 'perhaps', 'guess', 'possible', 'might', 'unsure'],
    "Certain": ['definitely', 'absolutely', 'certain', 'sure', 'always', 'never'],
    "Inhib": ['block', 'stop', 'prevent', 'constraint', 'restrain'],
    "Incl": ['with', 'include', 'also', 'and', 'plus'],
    "Excl": ['except', 'without', 'excluding', 'but', 'not'],
    "Percept": ['see', 'hear', 'feel', 'watch', 'listen', 'touch'],
    "See": ['see', 'watch', 'look', 'view', 'observe', 'sight'],
    "Hear": ['hear', 'listen', 'sound', 'noise', 'audio'],
    "Feel": ['feel', 'touch', 'sense', 'pain', 'comfort'],
    "Bio": ['eat', 'blood', 'pain', 'health', 'body', 'life', 'dead'],
    "Body": ['body', 'head', 'face', 'hand', 'leg', 'heart'],
    "Health": ['health', 'doctor', 'hospital', 'disease', 'cure', 'sick'],
    "Sexual": ['sex', 'sexual', 'kiss', 'romance'],
    "Ingest": ['eat', 'drink', 'food', 'hungry', 'meal', 'dinner'],
    "Relativ": ['move', 'go', 'come', 'arrive', 'leave', 'fast', 'slow', 'space', 'time'],
    "Motion": ['run', 'walk', 'jump', 'move', 'fly', 'drive', 'speed'],
    "Space": ['here', 'there', 'in', 'out', 'up', 'down', 'high', 'low', 'near', 'far'],
    "Time": ['time', 'day', 'hour', 'minute', 'year', 'month', 'week', 'today', 'tomorrow', 'yesterday'],
    "Work": ['work', 'job', 'office', 'boss', 'employee', 'career', 'project'],
    "Achiev": ['win', 'success', 'goal', 'achieve', 'triumph', 'victory', 'prize'],
    "Leisure": ['play', 'game', 'match', 'sport', 'fun', 'relax', 'holiday'],
    "Home": ['home', 'house', 'apartment', 'room', 'kitchen'],
    "Money": ['money', 'dollar', 'euro', 'cost', 'pay', 'price', 'rich', 'poor'],
    "Relig": ['god', 'church', 'faith', 'pray', 'religion', 'sacred'],
    "Death": ['death', 'dead', 'die', 'kill', 'fatal', 'mourn'],
    "Assent": ['yes', 'yeah', 'ok', 'okay', 'sure', 'agree', 'absolutely'],
    "Dissent": ['no', 'nope', 'nah', 'disagree', 'refuse', 'object'],
    "Nonflu": ['um', 'uh', 'er', 'hmm', 'ah'],
    "Filler": ['i mean', 'you know', 'you see'],
}


def load_news(path):
    """Read the json-lines file. Articles without a headline are removed. `text` = headline + short description."""
    news = pd.read_json(path, lines=True)
    news = news[news["headline"].str.strip() != ""].copy()
    news["text"] = news["headline"] + ". " + news["short_description"]          # the ". " keeps the last and first words apart
    news["TIMESTAMP"] = pd.to_datetime(news["date"])                              # the name the Reddit functions use
    return news.reset_index(drop=True)


def _pattern(words):
    """One regular expression for a word list (lower case; a list entry can be several words, "at the moment")."""
    parts = [re.escape(w[:-1].lower()) + r"\w*" if w.endswith("*") else re.escape(w.lower()) for w in words]
    return r"\b(?:" + "|".join(parts) + r")\b"


def add_scores(news, words=WORDS):
    """Add one column LIWC_<name> per list: the % of the words of the text that are in the list (like LIWC)."""
    text = news["text"].str.lower()
    n_words = text.str.count(r"\b\w+\b").clip(lower=1)
    out = news.copy()
    out["n_words"] = n_words
    for name, w in words.items():
        out[f"LIWC_{name}"] = 100 * text.str.count(_pattern(w)) / n_words
    return out


def score_coverage(news):
    """% of the articles where each score is above 0. A score that is 0 almost everywhere gives a weekly mean made of noise."""
    cols = [c for c in news.columns if c.startswith("LIWC_")]
    return (100 * (news[cols] > 0).mean()).rename("% of articles above 0")


def mentions(news, words):
    """True for the articles whose headline or description contains one of the words (regular expressions, case ignored)."""
    if not words:
        return pd.Series(False, index=news.index)
    return news["text"].str.contains("|".join(f"(?:{w})" for w in words), case=False, regex=True)


def news_posts(news, words, group="EXPOSED"):
    """The table the Reddit functions expect. The articles that mention one of `words` form ONE unit called `group`;
    the others stay in their section (an article counts in one unit only, like a post counts in its source subreddit)."""
    posts = news.copy()
    posts["SOURCE_SUBREDDIT"] = posts["category"].where(~mentions(news, words), group)
    posts["POST_ID"] = posts.index.astype(str)
    posts["kind"] = "news"
    return posts


def weekly_counts(posts, mask):
    """Number of articles per week (weeks start on Monday) for the rows where `mask` is True."""
    d = posts.loc[mask, "TIMESTAMP"].dt.normalize()
    return d.dt.to_period("W-SUN").value_counts().sort_index().rename("articles")


def news_summary(news):
    """The tables of the preliminary analysis: articles per year, per section, and the empty fields."""
    year = news["date"].dt.year
    return {
        "per year": news.groupby(year).size().rename("articles").to_frame().assign(
            sections=news.groupby(year)["category"].nunique(), words=news.groupby(year)["text"].apply(lambda t: t.str.split().str.len().mean()).round(1)),
        "per section": news["category"].value_counts().rename("articles").to_frame().assign(
            share=lambda t: (100 * t["articles"] / len(news)).round(1)),
        "empty fields": pd.Series({c: int((news[c].astype(str).str.strip() == "").sum()) for c in ["headline", "short_description", "authors"]}, name="empty"),
    }
