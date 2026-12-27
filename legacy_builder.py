"""Build the Ribbon Memory (darts, ribbons, disks) for a corpus.

Dart  = (entity, passage, token position, type)
Ribbon (tau) = darts of a passage, ordered by position
Disk (sigma) = darts sharing the same linked entity

Ingestion uses only NER + string normalisation (no LLM, no triples).
Linking is deliberately liberal (recall at abstraction).
"""
import json, re, sys, unicodedata
import spacy

TYPE_MAP = {
    "PERSON": "PER",
    "ORG": "ORG", "NORP": "ORG",
    "GPE": "LOC", "LOC": "LOC", "FAC": "LOC",
    "DATE": "DATE", "TIME": "DATE",
    "CARDINAL": "NUM", "QUANTITY": "NUM", "MONEY": "NUM", "PERCENT": "NUM", "ORDINAL": "NUM",
    "WORK_OF_ART": "WORK", "PRODUCT": "WORK", "EVENT": "MISC", "LAW": "MISC", "LANGUAGE": "MISC",
}
PRONOUNS = {"he", "she", "his", "her", "him", "hers", "they", "their", "them", "it", "its"}
GENERIC = {"county", "city", "state", "province", "district", "language", "languages", "people", "river",
           "island", "islands", "university", "college", "school", "club", "fc", "football", "band",
           "film", "album", "song", "novel", "company", "inc", "corporation", "party", "of", "kingdom"}
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def base(n: str) -> str:
    """Strip leading/trailing generic words: 'outagamie county' -> 'outagamie'."""
    toks = n.split()
    while len(toks) > 1 and toks[-1] in GENERIC:
        toks = toks[:-1]
    while len(toks) > 1 and toks[0] in GENERIC:
        toks = toks[1:]
    return " ".join(toks)


def identities(n: str, etype: str, alias_map) -> list:
    """Liberal linking: a mention may belong to several disks (recall at abstraction)."""
    ids = [n]
    b = base(n)
    if b and b != n:
        ids.append(b)
    for t in alias_map.get(n, ())[:3]:
        if t not in ids:
            ids.append(t)
    if etype == "DATE":
        ids += [y for y in YEAR.findall(n) if y not in ids]
    return ids


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().strip()
    s = re.sub(r"\s*\(.*?\)\s*", " ", s)          # drop "(band)", "(1999 film)"
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"^(the|a|an)\s+", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


LIBERAL = True
GAZETTEER = True
STOPGAZ = {"the", "this", "that", "there", "they", "these", "first", "second", "january", "february", "march", "april",
           "may", "june", "july", "august", "september", "october", "november", "december", "monday", "sunday"}


def build(corpus_path, out_path, coref=True):
    corpus = json.load(open(corpus_path))
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    passages, entities = [], {}

    def add_dart(eid, name, etype, pid, pos, kind):
        eids = identities(eid, etype, alias_map) if LIBERAL else [eid]
        for x in eids:
            e = entities.setdefault(x, {"name": name if x == eid else x, "types": {}, "passages": set()})
            e["types"][etype] = e["types"].get(etype, 0) + 1
            e["passages"].add(pid)
        return {"e": eid, "es": eids, "pos": pos, "type": etype, "kind": kind}

    texts = [c["text"] for c in corpus]
    alias_map = {}
    if LIBERAL:
        for c in corpus:
            t = c["title"]; tn = norm(t)
            for a in {norm(t.split(",")[0]), base(tn)}:
                if a and a != tn:
                    alias_map.setdefault(a, [])
                    if tn not in alias_map[a]:
                        alias_map[a].append(tn)
    # gazetteer of known entity names = passage titles (part of the memory, no gold information)
    gaz = {}
    if GAZETTEER:
        for c in corpus:
            for t in {c["title"], c["title"].split(",")[0], re.sub(r"\s*\(.*?\)", "", c["title"])}:
                n = norm(t)
                if n and (len(n.split()) > 1 or len(n) >= 4) and n not in STOPGAZ:
                    gaz.setdefault(n, norm(c["title"]))
        maxlen = max((len(k.split()) for k in gaz), default=1)
    for pid, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        title = corpus[pid]["title"]
        tnorm = norm(title)
        darts = []
        # title dart: the passage is about its title entity (position 0)
        title_type = None
        for ent in doc.ents:
            if norm(ent.text) == tnorm:
                title_type = TYPE_MAP.get(ent.label_, "MISC"); break
        if tnorm:
            darts.append(add_dart(tnorm, title, title_type or "MISC", pid, 0, "title"))
        # last-name alias for PERSON titles inside their own passage
        tparts = tnorm.split()
        for ent in doc.ents:
            n = norm(ent.text)
            if not n:
                continue
            etype = TYPE_MAP.get(ent.label_, "MISC")
            eid = n
            if n != tnorm and len(tparts) > 1 and n in (tparts[-1], tparts[0]):
                eid = tnorm  # "Erikson" inside the "Erik Erikson" passage
            darts.append(add_dart(eid, ent.text, etype, pid, ent.start + 1, "ner"))
        if GAZETTEER:
            at = {}
            for dt in darts:
                at.setdefault(dt["pos"], dt)
            toks = [t for t in doc]
            i = 0
            while i < len(toks):
                hit = None
                if toks[i].text[:1].isupper():
                    for L in range(min(maxlen, 8, len(toks) - i), 0, -1):
                        n = norm(doc[i:i + L].text)
                        if n in gaz:
                            hit = (L, n); break
                if hit:
                    L, n = hit
                    ids = list(dict.fromkeys([n, gaz[n]]))
                    if n != tnorm:
                        if (i + 1) in at:          # NER already has a dart here: add identities (multi-disk dart)
                            dt = at[i + 1]
                            new_ids = [x for x in ids if x not in dt["es"]]
                            dt["es"] = dt["es"] + new_ids
                        else:
                            dt = add_dart(n, doc[i:i + L].text, "MISC", pid, i + 1, "gaz")
                            darts.append(dt)
                            new_ids = [x for x in ids if x not in dt["es"]]
                            dt["es"] = dt["es"] + new_ids
                        for x in new_ids:
                            e = entities.setdefault(x, {"name": x, "types": {}, "passages": set()})
                            e["passages"].add(pid)
                            e["types"][dt["type"]] = e["types"].get(dt["type"], 0) + 1
                    i += L
                else:
                    i += 1
        if coref and tnorm:
            # cheap coreference: subject pronouns refer to the passage subject
            for tok in doc:
                if tok.lower_ in PRONOUNS and tok.dep_ in ("nsubj", "nsubjpass", "poss"):
                    darts.append(add_dart(tnorm, title, title_type or "MISC", pid, tok.i + 1, "coref"))
        darts.sort(key=lambda d: d["pos"])
        words = [t.text for t in doc]
        passages.append({"id": pid, "title": title, "text": corpus[pid]["text"],
                         "n_tok": len(words) + 1, "darts": darts,
                         "lower_tokens": ["<t>"] + [w.lower() for w in words]})
        if pid % 2000 == 0:
            print(out_path, pid, flush=True)

    ents = {}
    for eid, e in entities.items():
        etype = max(e["types"].items(), key=lambda kv: kv[1])[0]
        ents[eid] = {"name": e["name"], "type": etype, "passages": sorted(e["passages"])}
    json.dump({"passages": passages, "entities": ents}, open(out_path, "w"))
    nd = sum(len(p["darts"]) for p in passages)
    print("DONE", out_path, "passages", len(passages), "entities", len(ents), "darts", nd, flush=True)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
