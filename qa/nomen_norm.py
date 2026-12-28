"""Normalization matching the original pilot's gazetteer, not surface rewriting."""
import re
import unicodedata

def norm(x):
    x = unicodedata.normalize('NFKD', str(x))
    x = ''.join(c for c in x if not unicodedata.combining(c)).lower()
    x = re.sub(r"[’']s\b", '', x)
    x = re.sub(r'[^\w\s]', ' ', x)
    return ' '.join(re.sub(r'^\s*(the|a|an)\s+', '', x).split())
