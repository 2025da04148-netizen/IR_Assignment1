import io
import re
import time
import zipfile
from collections import defaultdict, Counter
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Information Retrieval Lab", layout="wide")
st.title("Information Retrieval System")
st.caption("Interactive IR workflow: preprocessing • inverted / phrase indexes • dictionary trees • tolerant retrieval")

STOP_WORDS = set("""
a an the and or but if while with of at by for from to in on into is are was were be been being
this that these those it its as we you your they them their he she his her i me my our us can could
will would should may might do does did have has had not no so than then also such
""".split())

def tokenize(text):
    # Keep internal apostrophes; hyphens are handled in a separate selectable step.
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text)

def normalize_hyphens(text, mode):
    if mode == "Split into terms":
        return re.sub(r"(?<=[A-Za-z0-9])[-–—](?=[A-Za-z0-9])", " ", text)
    if mode == "Join terms":
        return re.sub(r"(?<=[A-Za-z0-9])[-–—](?=[A-Za-z0-9])", "", text)
    return text

def simple_stem(word):
    w = word.lower()
    # A compact suffix stemmer for demonstrative coursework use (not a full Porter implementation).
    for suffix in ("ingly", "edly", "ments", "ment", "ness", "ation", "ations", "ing", "ers", "ies", "ied", "ed", "es", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            if suffix in ("ies", "ied"):
                return w[:-3] + "y"
            return w[:-len(suffix)]
    return w

IRREGULAR = {"better":"good", "best":"good", "was":"be", "were":"be", "is":"be", "are":"be",
             "children":"child", "men":"man", "women":"woman", "mice":"mouse", "indices":"index"}
def simple_lemma(word):
    w = word.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ing"):
        root = w[:-3]
        if len(root) > 2 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w

def preprocess(text, lowercase=True, remove_stop=True, hyphen_mode="Split into terms", method="None"):
    text = normalize_hyphens(text, hyphen_mode)
    raw = tokenize(text)
    terms = [t.lower() if lowercase else t for t in raw]
    if remove_stop:
        terms = [t for t in terms if t.lower() not in STOP_WORDS]
    if method == "Stemming":
        terms = [simple_stem(t) for t in terms]
    elif method == "Lemmatization":
        terms = [simple_lemma(t) for t in terms]
    return raw, terms

def read_uploaded_files(uploaded, zip_upload):
    docs = {}
    if uploaded:
        for f in uploaded:
            name = Path(f.name).name
            try:
                if name.lower().endswith(".txt"):
                    docs[name] = f.getvalue().decode("utf-8", errors="ignore")
                elif name.lower().endswith(".csv"):
                    docs[name] = f.getvalue().decode("utf-8", errors="ignore")
                elif name.lower().endswith(".md"):
                    docs[name] = f.getvalue().decode("utf-8", errors="ignore")
            except Exception:
                continue
    if zip_upload:
        try:
            with zipfile.ZipFile(io.BytesIO(zip_upload.getvalue())) as zf:
                for name in zf.namelist():
                    if name.lower().endswith((".txt", ".md", ".csv")) and not name.endswith("/"):
                        docs[Path(name).name] = zf.read(name).decode("utf-8", errors="ignore")
        except Exception as exc:
            st.error(f"Could not read ZIP: {exc}")
    return docs

def build_indexes(docs, settings):
    inverted = defaultdict(dict)
    positions = defaultdict(lambda: defaultdict(list))
    biwords = defaultdict(set)
    processed = {}
    for doc_id, (name, text) in enumerate(docs.items()):
        raw, terms = preprocess(text, **settings)
        processed[name] = {"raw": raw, "terms": terms}
        for pos, term in enumerate(terms):
            inverted[term][name] = inverted[term].get(name, 0) + 1
            positions[term][name].append(pos)
        for a, b in zip(terms, terms[1:]):
            biwords[f"{a} {b}"].add(name)
    return dict(inverted), positions, biwords, processed

def phrase_positional(query, positions, settings):
    _, qterms = preprocess(query, **settings)
    if not qterms:
        return []
    candidates = set(positions.get(qterms[0], {}).keys())
    for term in qterms[1:]:
        candidates &= set(positions.get(term, {}).keys())
    hits = []
    for doc in candidates:
        starts = set(positions[qterms[0]][doc])
        for offset, term in enumerate(qterms[1:], 1):
            starts &= {p-offset for p in positions[term][doc]}
        if starts:
            hits.append(doc)
    return sorted(hits)

def phrase_biword(query, biwords, settings):
    _, qterms = preprocess(query, **settings)
    if len(qterms) < 2:
        return []
    pairs = [f"{a} {b}" for a,b in zip(qterms, qterms[1:])]
    sets = [biwords.get(pair, set()) for pair in pairs]
    return sorted(set.intersection(*map(set, sets))) if sets else []

def levenshtein(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]

def wildcard_search(pattern, vocabulary):
    regex = "^" + re.escape(pattern.lower()).replace(r"\*", ".*").replace(r"\?", ".") + "$"
    return sorted([t for t in vocabulary if re.match(regex, t)])

def kgrams(term, k=3):
    padded = "$" + term + "$"
    return {padded[i:i+k] for i in range(max(0, len(padded)-k+1))}

class BSTNode:
    def __init__(self, key):
        self.key, self.left, self.right = key, None, None
class BST:
    def __init__(self, keys):
        self.root = None
        for key in keys: self.insert(key)
    def insert(self, key):
        if self.root is None:
            self.root = BSTNode(key); return
        cur = self.root
        while True:
            if key < cur.key:
                if cur.left is None: cur.left = BSTNode(key); return
                cur = cur.left
            elif key > cur.key:
                if cur.right is None: cur.right = BSTNode(key); return
                cur = cur.right
            else: return
    def search(self, key):
        cur, visits = self.root, 0
        while cur:
            visits += 1
            if key == cur.key: return True, visits
            cur = cur.left if key < cur.key else cur.right
        return False, visits

class BTreeNode:
    def __init__(self, leaf=True):
        self.leaf, self.keys, self.children = leaf, [], []
class BTree:
    # Minimum degree t=3. All leaves remain at the same depth.
    def __init__(self, keys, t=3):
        self.t=t; self.root=BTreeNode()
        for key in keys: self.insert(key)
    def split_child(self, parent, i):
        t=self.t; y=parent.children[i]; z=BTreeNode(y.leaf)
        median=y.keys[t-1]; z.keys=y.keys[t:]; y.keys=y.keys[:t-1]
        if not y.leaf:
            z.children=y.children[t:]; y.children=y.children[:t]
        parent.children.insert(i+1,z); parent.keys.insert(i,median)
    def insert_nonfull(self, node, key):
        i=len(node.keys)-1
        if node.leaf:
            node.keys.append("")
            while i>=0 and key<node.keys[i]:
                node.keys[i+1]=node.keys[i]; i-=1
            if i<0 or node.keys[i]!=key: node.keys[i+1]=key
            else: node.keys.pop()
        else:
            while i>=0 and key<node.keys[i]: i-=1
            i+=1
            if i < len(node.keys) and node.keys[i] == key: return
            if len(node.children[i].keys)==2*self.t-1:
                self.split_child(node,i)
                if key>node.keys[i]: i+=1
                elif key==node.keys[i]: return
            self.insert_nonfull(node.children[i],key)
    def insert(self,key):
        r=self.root
        if len(r.keys)==2*self.t-1:
            s=BTreeNode(False); s.children=[r]; self.root=s; self.split_child(s,0)
            self.insert_nonfull(s,key)
        else: self.insert_nonfull(r,key)
    def search(self,key):
        node=self.root; visits=0
        while node:
            visits+=1; i=0
            while i<len(node.keys) and key>node.keys[i]: i+=1
            if i<len(node.keys) and key==node.keys[i]: return True,visits
            if node.leaf: return False,visits
            node=node.children[i]
        return False,visits

# Sidebar: corpus ingestion
st.sidebar.header("1. Document collection")
st.sidebar.write("Upload TXT / CSV / Markdown files, or a ZIP containing them.")
uploaded = st.sidebar.file_uploader("Upload documents", type=["txt","csv","md"], accept_multiple_files=True)
zip_upload = st.sidebar.file_uploader("Or upload a ZIP collection", type=["zip"])
docs = read_uploaded_files(uploaded, zip_upload)
if not docs:
    st.sidebar.info("No upload detected. Build the real arXiv corpus first with: python build_dataset.py")
    data_dir = Path(__file__).parent / "dataset"
    if data_dir.exists():
        docs = {p.name:p.read_text(encoding="utf-8", errors="ignore") for p in sorted(data_dir.glob("*.txt"))}
    if not docs:
        st.error("No documents found. Run `python build_dataset.py` in the project folder, then restart Streamlit.")
        st.stop()

st.sidebar.header("2. Preprocessing options")
lowercase = st.sidebar.checkbox("Lowercasing", True)
remove_stop = st.sidebar.checkbox("Stop-word removal", True)
hyphen_mode = st.sidebar.selectbox("Hyphen handling", ["Split into terms","Keep hyphen","Join terms"])
method = st.sidebar.selectbox("Morphological normalization", ["None","Stemming","Lemmatization"])
settings = {"lowercase":lowercase, "remove_stop":remove_stop, "hyphen_mode":hyphen_mode, "method":method}
inverted, positional, biword, processed = build_indexes(docs, settings)
vocab = sorted(inverted)

st.sidebar.header("3. Retrieval method")
mode = st.sidebar.radio("Choose task", ["Ranked keyword search","Phrase query comparison","Dictionary tree comparison","Tolerant retrieval","Preprocessing inspection"])

tab1, tab2, tab3 = st.tabs(["Collection & workflow","Indexes & experiments","Inference & limitations"])
with tab1:
    st.subheader("A. End-to-end workflow")
    c1,c2,c3 = st.columns(3)
    c1.metric("Documents loaded", len(docs))
    c2.metric("Vocabulary size", len(vocab))
    c3.metric("Indexed term occurrences", sum(sum(x.values()) for x in inverted.values()))
    with st.expander("View uploaded documents", expanded=True):
        for name, body in list(docs.items())[:60]:
            st.markdown(f"**{name}**")
            st.write(body[:700] + ("…" if len(body)>700 else ""))
    st.subheader("Query")
    query = st.text_input("Enter a search query", placeholder="e.g. positional index")
    if st.button("Run selected retrieval task", type="primary"):
        if not query.strip():
            st.warning("Enter a query first.")
        elif mode == "Ranked keyword search":
            qterms = preprocess(query, **settings)[1]
            scores=Counter()
            for term in qterms:
                for doc,tf in inverted.get(term,{}).items():
                    scores[doc] += tf
            st.write("Processed query terms:", qterms)
            st.dataframe([{"Document":d,"Term-frequency score":s} for d,s in scores.most_common(20)], use_container_width=True)
        elif mode == "Phrase query comparison":
            b=phrase_biword(query,biword,settings)
            p=phrase_positional(query,positional,settings)
            a,bcol=st.columns(2)
            a.metric("Biword candidates",len(b)); bcol.metric("Positional exact matches",len(p))
            a.write("Biword results"); a.write(b)
            bcol.write("Positional results"); bcol.write(p)
            st.info("For multiword phrases, intersecting adjacent biword postings can admit false positives when the pairs occur at different positions. Positional verification enforces one consecutive ordered sequence.")
        elif mode == "Dictionary tree comparison":
            st.write("Use the Dictionary tree comparison section below for repeated-query timing.")
        elif mode == "Tolerant retrieval":
            st.write("Use the Tolerant retrieval section below.")
        else:
            st.write("Use the Preprocessing inspection section below.")
with tab2:
    st.subheader("B. Preprocessing and index representations")
    if docs:
        sample_name=st.selectbox("Inspect document",list(docs.keys()))
        raw,terms=preprocess(docs[sample_name],**settings)
        col1,col2=st.columns(2)
        col1.write("Original tokens"); col1.code(" ".join(raw[:100]))
        col2.write("Processed tokens"); col2.code(" ".join(terms[:100]))
    with st.expander("Inverted index (term → document: frequency)"):
        term_view=st.selectbox("Choose indexed term",vocab)
        st.json(inverted.get(term_view,{}))
    with st.expander("Positional index (term → document: positions)"):
        pos_term=st.selectbox("Choose positional term",vocab,key="pos_term")
        st.json({d:p for d,p in positional[pos_term].items()})
    with st.expander("Biword index"):
        st.write({k:sorted(v) for k,v in list(biword.items())[:40]})
    st.subheader("C. Phrase query experiment")
    phrase=st.text_input("Phrase to compare", "positional index", key="phrase")
    if st.button("Compare phrase indexes"):
        bres=phrase_biword(phrase,biword,settings); pres=phrase_positional(phrase,positional,settings)
        st.write({"Biword results":bres,"Positional results":pres})
        st.write("Biword false-positive candidates:",sorted(set(bres)-set(pres)))
    st.subheader("D. BST vs B-tree dictionary experiment")
    st.caption("The dictionary contains unique normalized terms. Query timings are measured locally and are sensitive to machine load and cache state.")
    if st.button("Run tree benchmark"):
        bst=BST(vocab); btree=BTree(vocab)
        sample_queries=(vocab[:10] + ["notaword"] + vocab[-10:]) if vocab else []
        rows=[]
        for q in sample_queries:
            t0=time.perf_counter(); found_b,vis_b=bst.search(q); bst_ms=(time.perf_counter()-t0)*1000
            t0=time.perf_counter(); found_t,vis_t=btree.search(q); bt_ms=(time.perf_counter()-t0)*1000
            rows.append({"Query":q,"Found":found_b,"BST nodes visited":vis_b,"B-tree nodes visited":vis_t,"BST time (ms)":bst_ms,"B-tree time (ms)":bt_ms})
        st.dataframe(rows,use_container_width=True)
        st.write("Median BST query time (ms):",round(sorted(r["BST time (ms)"] for r in rows)[len(rows)//2],6))
        st.write("Median B-tree query time (ms):",round(sorted(r["B-tree time (ms)"] for r in rows)[len(rows)//2],6))
        st.info("B-tree typically reduces tree height and node/page visits for large dictionaries. For this in-memory small corpus, wall-clock differences may be negligible; node visits and repeated medians are more interpretable.")
    st.subheader("E. Tolerant retrieval")
    tol_query=st.text_input("Wildcard or possibly misspelled term","retrie*")
    if st.button("Run tolerant search"):
        if "*" in tol_query or "?" in tol_query:
            st.write("Wildcard matches:",wildcard_search(tol_query,vocab))
        else:
            ranked=sorted(((levenshtein(tol_query.lower(),term),term) for term in vocab),key=lambda x:(x[0],x[1]))
            grams=kgrams(tol_query.lower())
            kg=[]
            for term in vocab:
                overlap=len(grams & kgrams(term))
                if overlap: kg.append((overlap,term))
            st.write("Edit-distance suggestions (distance, term):",ranked[:10])
            st.write("K-gram overlap suggestions (overlap, term):",sorted(kg,reverse=True)[:10])
with tab3:
    st.subheader("F. Stemming vs lemmatization comparison")
    st.write("Use the same query set and corpus while changing the morphological normalization selector in the sidebar. The table below reports a reproducible coverage proxy: number of documents matching at least one normalized query term. It is not a substitute for human relevance judgements.")
    comparison_queries=["retrieval systems","documents indexing","machine learning","process control","database indexes","searching queries"]
    rows=[]
    for norm in ["Stemming","Lemmatization"]:
        cfg={**settings,"method":norm}
        idx,_,_,_=build_indexes(docs,cfg)
        hits=0
        for q in comparison_queries:
            qterms=preprocess(q,**cfg)[1]
            if any(t in idx for t in qterms): hits+=1
        rows.append({"Method":norm,"Queries with at least one vocabulary match":hits,"Total queries":len(comparison_queries)})
    st.dataframe(rows,use_container_width=True)
    st.write("Interpretation: stemming is aggressive and may conflate unrelated forms; lemmatization is generally more linguistically meaningful but this lightweight implementation uses conservative rules and an irregular-form list. Judge retrieval quality with a labelled query set before making a definitive claim.")
    st.subheader("G. Required inference and discussion")
    st.markdown("""
- **Preprocessing:** Lowercasing merges case variants; stop-word removal reduces postings and index size for keyword search. Do not remove stop words blindly for exact phrase search because it can change adjacency.
- **Stemming vs lemmatization:** Select the method that gives the best measured precision/recall on labelled queries. This demo's rule-based lemmatizer is intentionally lightweight; a full WordNet/spaCy lemmatizer may improve linguistic quality.
- **Phrase index:** Positional indexing is more accurate for multiword phrases because it verifies exact token order and adjacency. Biword indexing is compact and fast for two-word phrases but may yield false positives for longer phrases.
- **Tree structure:** A B-tree has bounded height and fewer node/page accesses as dictionaries grow. A BST can become skewed and approach linear search; actual timings depend on insertion order and hardware.
- **Tolerance:** Wildcards, edit distance, and k-gram overlap recover useful candidates from partial or misspelled terms, but suggestions require thresholds and user confirmation.
- **Limitations:** Small synthetic corpus; no relevance judgements; simplified stemming/lemmatization; in-memory indexes; TXT/CSV/MD ingestion only; no ranked BM25 implementation; timing noise.
- **Improvements:** Add PDF/DOCX parsing, BM25 ranking, labelled relevance assessments, precision/recall/MAP, stemming/lemmatization libraries, persistent indexes, language detection, and larger benchmark corpora.
""")
    st.warning("Submission evidence: run this app in the BITS virtual lab, capture genuine screenshots of the working front end and benchmark outputs, and insert them into your report. The app cannot create evidence of a virtual-lab session by itself.")

st.sidebar.markdown("---")
st.sidebar.caption(f"Active corpus: {len(docs)} documents | Active normalization: {method}")
