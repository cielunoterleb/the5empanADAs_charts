import numpy as np
import pandas as pd


# ---------- Configuration ----------
TOP_N = 10                       # number of subreddits shown in the "top" tables
SEPARATOR_WIDTH = 70             # width of the lines drawn by section()



def section(title):
    """
    Print a title framed by two separator lines, to keep long notebook outputs easy to scan.

    :param title: str, text of the title
    :return: None
    """
    line = "=" * SEPARATOR_WIDTH
    print(f"\n{line}\n{title}\n{line}")


def top_table(deg, n=TOP_N):
    """
    List the subreddits with the most links, with their share of all links.

    :param deg: pandas.Series, number of links per subreddit (the subreddit name is the index)
    :param n: int, number of subreddits to show
    :return: pandas.DataFrame indexed by subreddit name, with the columns "links" and
             "share of all links", formatted as text for display
    """
    table = deg.nlargest(n).rename("links").to_frame()
    table["share of all links"] = (table["links"] / deg.sum()).map("{:.1%}".format)
    table["links"] = table["links"].map("{:,}".format)
    table.index = table.index.astype(str)      # category index -> plain strings
    table.index.name = None
    return table

