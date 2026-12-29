"""Lets the scripts here read the recordings with AutoPalace's tools, in the folder next to this one."""
import os, sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "AutoPalace", "tools"))


class Lists:
    """A list of ids per row, where millions of rows share a few thousand lists: `each` has them once, `row` says which one a row has."""

    def __init__(self, each, row): self.each, self.row = each, row
    def __len__(self): return len(self.row)
    def __getitem__(self, i): return self.each[self.row[i]]


def lists_of(d, name):
    """A column of ids of risk_data.py's file."""
    return Lists([t.split() for t in d[name]], d[name + "_row"])
