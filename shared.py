"""Lets the scripts here read the recordings with AutoPalace's tools, in the folder next to this one."""
import os, sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "AutoPalace", "tools"))
