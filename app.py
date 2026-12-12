import io, re, time, zipfile, math
from pathlib import Path
from collections import defaultdict, Counter
import streamlit as st
import pandas as pd

st.set_page_config(page_title="BITS Pilani | Information Retrieval Lab", page_icon="🔎", layout="wide")

# --------------------------- Core text processing ---------------------------
STOP_WORDS = set("""a an the and or but if while with of at by for from to in on into is are was were be been being this that these those it its as we you your they them their he she his her i me my our us can could will would should may might do does did have has had not no so than then also such""".split())
IRREGULAR = {"better":"good","best":"good","was":"be","were":"be","is":"be","are":"be","children":"child","men":"man","women":"woman","mice":"mouse","indices":"index","geese":"goose","feet":"foot","teeth":"tooth"}

def tokenize(text):
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", str(text))

def normalize_hyphens(text, mode):
    if mode == "Split into terms": return re.sub(r"(?<=[A-Za-z0-9])[-–—](?=[A-Za-z0-9])", " ", text)
    if mode == "Join terms": return re.sub(r"(?<=[A-Za-z0-9])[-–—](?=[A-Za-z0-9])", "", text)
    return text

def stem_word(word):
    w=word.lower()
    # Compact suffix stemmer for a transparent, dependency-free demonstration.
    rules=[("ization","ize"),("ational","ate"),("fulness","ful"),("ousness","ous"),("iveness","ive"),("ingly",""),("edly",""),("ments",""),("ment",""),("ness",""),("ation","ate"),("ations","ate"),("ing",""),("ers",""),("ies","y"),("ied","y"),("ed",""),("es",""),("s","")]
    for suf,rep in rules:
        if len(w)>len(suf)+2 and w.endswith(suf):
            out=w[:-len(suf)]+rep
            if suf in ("ing","ingly","ed","edly") and len(out)>2 and len(out)>1 and out[-1]==out[-2]: out=out[:-1]
            return out
    return w

def lemma_word(word):
    w=word.lower()
    if w in IRREGULAR: return IRREGULAR[w]
    if len(w)>5 and w.endswith("ies"): return w[:-3]+"y"
    if len(w)>5 and w.endswith("ing"):
        root=w[:-3]
        if len(root)>2 and root[-1]==root[-2]: root=root[:-1]
        return root
    if len(w)>4 and w.endswith("ed"):
        root=w[:-2]
        if len(root)>2 and root[-1]==root[-2]: root=root[:-1]
        return root
    if len(w)>3 and w.endswith("s") and not w.endswith("ss"): return w[:-1]
    return w

def preprocess(text, lowercase=True, remove_stop=True, hyphen_mode="Split into terms", method="None"):
    raw=tokenize(normalize_hyphens(str(text),hyphen_mode))
    terms=[x.lower() if lowercase else x for x in raw]
    if remove_stop: terms=[x for x in terms if x.lower() not in STOP_WORDS]
    if method=="Stemming": terms=[stem_word(x) for x in terms]
    elif method=="Lemmatization": terms=[lemma_word(x) for x in terms]
    return raw,terms

def read_uploads(files, zip_file):
    docs={}
    def add(name, data):
        suffix=Path(name).suffix.lower()
        try:
            if suffix in (".txt",".md",".csv"): docs[Path(name).name]=data.decode("utf-8-sig",errors="ignore")
            elif suffix==".pdf":
                try:
                    from pypdf import PdfReader
                    reader=PdfReader(io.BytesIO(data)); docs[Path(name).name]="\n".join(p.extract_text() or "" for p in reader.pages)
                except Exception: st.warning(f"Could not parse {name}; install pypdf to enable PDF extraction.")
            elif suffix==".docx":
                try:
                    from docx import Document
                    d=Document(io.BytesIO(data)); docs[Path(name).name]="\n".join(p.text for p in d.paragraphs)
                except Exception: st.warning(f"Could not parse {name}; install python-docx to enable DOCX extraction.")
        except Exception: pass
    for f in files or []: add(f.name,f.getvalue())
    if zip_file:
        try:
            with zipfile.ZipFile(io.BytesIO(zip_file.getvalue())) as z:
                for n in z.namelist():
                    if not n.endswith("/") and Path(n).suffix.lower() in (".txt",".md",".csv",".pdf",".docx"): add(n,z.read(n))
        except Exception as e: st.error(f"ZIP could not be read: {e}")
    return docs

def build_indexes(docs, cfg):
    inv=defaultdict(dict); pos=defaultdict(lambda:defaultdict(list)); bi=defaultdict(set); processed={}
    for name,body in docs.items():
        raw,toks=preprocess(body,**cfg); processed[name]={"raw":raw,"terms":toks}
        for i,t in enumerate(toks):
            inv[t][name]=inv[t].get(name,0)+1; pos[t][name].append(i)
        for a,b in zip(toks,toks[1:]): bi[a+" "+b].add(name)
    return dict(inv),pos,bi,processed

def phrase_pos(query, pos, cfg):
    q=preprocess(query,**cfg)[1]
    if not q:return []
    docs=set(pos.get(q[0],{}))
    for t in q[1:]: docs &= set(pos.get(t,{}))
    out=[]
    for d in docs:
        starts=set(pos[q[0]][d])
        for offset,t in enumerate(q[1:],1): starts &= {p-offset for p in pos[t][d]}
        if starts:out.append(d)
    return sorted(out)

def phrase_bi(query, bi, cfg):
    q=preprocess(query,**cfg)[1]
    if len(q)<2:return []
    postings=[bi.get(a+" "+b,set()) for a,b in zip(q,q[1:])]
    return sorted(set.intersection(*(set(x) for x in postings))) if postings else []

def edit_distance(a,b):
    a,b=a.lower(),b.lower(); prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def spelling_edits1(word):
    """Generate all single-edit spelling variants (deletion, transposition, replacement, insertion)."""
    letters="abcdefghijklmnopqrstuvwxyz"
    splits=[(word[:i],word[i:]) for i in range(len(word)+1)]
    deletes=[L+R[1:] for L,R in splits if R]
    transposes=[L+R[1]+R[0]+R[2:] for L,R in splits if len(R)>1]
    replaces=[L+c+R[1:] for L,R in splits if R for c in letters]
    inserts=[L+c+R for L,R in splits for c in letters]
    return set(deletes+transposes+replaces+inserts)

def spelling_suggestions(word, vocabulary, frequencies, max_distance=2):
    """Frequency-ranked Norvig-style spelling suggestions from the corpus vocabulary."""
    w=word.lower().strip()
    if not w:
        return []
    vocab=set(vocabulary)
    if w in vocab:
        return [(w,0,frequencies.get(w,0))]
    candidates=spelling_edits1(w) & vocab
    if not candidates and max_distance>=2:
        candidates=set()
        for e in spelling_edits1(w):
            candidates.update(spelling_edits1(e) & vocab)
    return sorted([(t,edit_distance(w,t),frequencies.get(t,0)) for t in candidates], key=lambda x:(-x[2],x[1],x[0]))

def kgrams(term,k=3):
    p="$"+term.lower()+"$"
    return {p[i:i+k] for i in range(max(0,len(p)-k+1))}

def soundex(word):
    w=re.sub("[^A-Za-z]","",word).upper()
    if not w:return ""
    codes={**dict.fromkeys("BFPV","1"),**dict.fromkeys("CGJKQSXZ","2"),**dict.fromkeys("DT","3"),"L":"4",**dict.fromkeys("MN","5"),"R":"6"}
    first=w[0]; out=[]; prev=codes.get(first,"0")
    for ch in w[1:]:
        c=codes.get(ch,"0")
        if c!="0" and c!=prev:out.append(c)
        prev=c
    return (first+"".join(out)+"000")[:4]

# ------------------------------ Search trees -------------------------------
class BSTNode:
    def __init__(self,k):self.key=k;self.left=None;self.right=None
class BST:
    def __init__(self,keys):
        self.root=None
        for k in keys:self.insert(k)
    def insert(self,k):
        if self.root is None:self.root=BSTNode(k);return
        n=self.root
        while True:
            if k<n.key:
                if n.left is None:n.left=BSTNode(k);return
                n=n.left
            elif k>n.key:
                if n.right is None:n.right=BSTNode(k);return
                n=n.right
            else:return
    def search(self,k):
        n=self.root;v=0
        while n:
            v+=1
            if k==n.key:return True,v
            n=n.left if k<n.key else n.right
        return False,v

def balanced_bst_order(sorted_keys):
    """Return median-first insertion order so the BST is height-balanced."""
    ordered=[]
    def visit(lo,hi):
        if lo>=hi:return
        mid=(lo+hi)//2
        ordered.append(sorted_keys[mid])
        visit(lo,mid)
        visit(mid+1,hi)
    visit(0,len(sorted_keys))
    return ordered

class BTNode:
    def __init__(self,leaf=True):self.leaf=leaf;self.keys=[];self.children=[]
class BTree:
    def __init__(self,keys,t=3):self.t=t;self.root=BTNode();[self.insert(k) for k in keys]
    def split(self,p,i):
        t=self.t;y=p.children[i];z=BTNode(y.leaf);mid=y.keys[t-1];z.keys=y.keys[t:];y.keys=y.keys[:t-1]
        if not y.leaf:z.children=y.children[t:];y.children=y.children[:t]
        p.children.insert(i+1,z);p.keys.insert(i,mid)
    def insert_nonfull(self,n,k):
        i=len(n.keys)-1
        if n.leaf:
            n.keys.append(None)
            while i>=0 and k<n.keys[i]:n.keys[i+1]=n.keys[i];i-=1
            n.keys[i+1]=k
        else:
            while i>=0 and k<n.keys[i]:i-=1
            i+=1
            if i<len(n.keys) and n.keys[i]==k:return
            if len(n.children[i].keys)==2*self.t-1:
                self.split(n,i)
                if k>n.keys[i]:i+=1
                elif k==n.keys[i]:return
            self.insert_nonfull(n.children[i],k)
    def insert(self,k):
        r=self.root
        if k in r.keys:return
        if len(r.keys)==2*self.t-1:
            s=BTNode(False);s.children=[r];self.root=s;self.split(s,0);self.insert_nonfull(s,k)
        else:self.insert_nonfull(r,k)
    def search(self,k):
        n=self.root;v=0
        while n:
            v+=1;i=0
            while i<len(n.keys) and k>n.keys[i]:i+=1
            if i<len(n.keys) and n.keys[i]==k:return True,v
            if n.leaf:return False,v
            n=n.children[i]
        return False,v

# ------------------------------ Data loading -------------------------------
st.title("🔎 End-to-End Information Retrieval System")
st.caption("BITS Pilani WILP · Interactive document processing, indexing, phrase search, dictionary structures and tolerant retrieval")
with st.sidebar:
    st.header("Document collection")
    uploaded=st.file_uploader("Upload documents",type=["txt","csv","md","pdf","docx"],accept_multiple_files=True)
    zip_upload=st.file_uploader("Or upload a ZIP collection",type=["zip"])
    st.divider();st.header("Global preprocessing")
    lowercase=st.checkbox("Lowercasing",True);remove_stop=st.checkbox("Stop-word removal",True)
    hyphen=st.selectbox("Hyphen handling",["Split into terms","Keep hyphen","Join terms"])
    morph=st.selectbox("Morphological normalization",["None","Stemming","Lemmatization"])
    st.caption("The same selected settings are applied consistently to the active indexes and query terms.")
    st.divider();st.caption("Supported uploads: TXT, CSV, Markdown, PDF* and DOCX*. *PDF/DOCX parsing requires optional packages.")

docs=read_uploads(uploaded,zip_upload)
if not docs:
    dataset=Path(__file__).parent/"dataset"
    if dataset.exists():
        for p in sorted(dataset.glob("*.txt")):
            try:docs[p.name]=p.read_text(encoding="utf-8",errors="ignore")
            except Exception:pass
if not docs:
    st.info("Upload a collection or place .txt files in a `dataset` folder beside app.py.")
    st.stop()

cfg={"lowercase":lowercase,"remove_stop":remove_stop,"hyphen_mode":hyphen,"method":morph}
inv,pos,bi,processed=build_indexes(docs,cfg);vocab=sorted(inv);doc_count=len(docs)
raw_count=sum(len(x["raw"]) for x in processed.values());token_count=sum(len(x["terms"]) for x in processed.values())

# Dashboard overview
m1,m2,m3,m4,m5=st.columns(5)
m1.metric("Documents",f"{doc_count}");m2.metric("Vocabulary",f"{len(vocab):,}");m3.metric("Raw tokens",f"{raw_count:,}");m4.metric("Indexed tokens",f"{token_count:,}");m5.metric("Index terms",f"{len(inv):,}")
if doc_count<50:st.warning("The assignment asks for at least 50 documents. The active collection currently has fewer than 50.")

# Top-level section navigation
A,B,C,D,E,F,G=st.tabs(["A · Workflow","B · Preprocessing","C · Phrase queries","D · Dictionary search","E · Tolerant retrieval","F · Search evaluation","G · Inference & discussion"])

with A:
    st.header("A. Streamlit-based end-to-end workflow")
    left,right=st.columns([1.15,1])
    with left:
        st.subheader("Collection explorer")
        filter_text=st.text_input("Filter by filename or document content",placeholder="Enter a keyword or filename")
        type_filter=st.multiselect("File type",sorted({Path(n).suffix.lower() or "(no extension)" for n in docs}),default=sorted({Path(n).suffix.lower() or "(no extension)" for n in docs}))
        rows=[]
        for name,body in docs.items():
            if Path(name).suffix.lower() not in type_filter and (Path(name).suffix.lower() or "(no extension)") not in type_filter:continue
            if filter_text and filter_text.lower() not in name.lower() and filter_text.lower() not in body.lower():continue
            rows.append({"Document":name,"Words":len(tokenize(body)),"Processed tokens":len(processed[name]["terms"]),"Characters":len(body)})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True,height=300)
    with right:
        st.subheader("Collection composition")
        ext=Counter(Path(n).suffix.lower() or "(none)" for n in docs)
        st.bar_chart(pd.DataFrame({"Documents":ext}).sort_values("Documents",ascending=False))
        st.subheader("Inspect a document")
        selected=st.selectbox("Choose document",list(docs),key="doc_inspect")
        with st.expander("View original content",expanded=False):st.text(docs[selected][:12000])
    st.subheader("End-to-end query interface")
    q=st.text_input("Enter search query",key="main_query",placeholder="e.g. information retrieval")
    method=st.selectbox("Retrieval technique",["Ranked keyword (term-frequency)","Exact phrase (positional)","Phrase candidates (biword)"],key="main_retrieval")
    if st.button("Search collection",type="primary",key="main_search"):
        qterms=preprocess(q,**cfg)[1]
        st.write("**Processed query terms:**",qterms)
        if method.startswith("Ranked"):
            scores=Counter()
            for t in qterms:
                for d,tf in inv.get(t,{}).items():scores[d]+=tf
            result=[{"Rank":i+1,"Document":d,"TF score":s} for i,(d,s) in enumerate(scores.most_common(25))]
            st.dataframe(pd.DataFrame(result),use_container_width=True,hide_index=True)
        else:
            hits=phrase_pos(q,pos,cfg) if "positional" in method else phrase_bi(q,bi,cfg)
            st.metric("Matching documents",len(hits));st.dataframe(pd.DataFrame({"Document":hits}),use_container_width=True,hide_index=True)

with B:
    st.header("B. Text preprocessing and index creation")
    st.write("Inspect each transformation and compare morphological normalization methods on the active collection.")
    sample=st.selectbox("Document to inspect",list(docs),key="b_sample")
    raw,toks=preprocess(docs[sample],**cfg)
    x,y,z=st.columns(3);x.metric("Original tokens",len(tokenize(docs[sample])));y.metric("Processed tokens",len(toks));z.metric("Unique terms",len(set(toks)))
    t1,t2,t3=st.tabs(["Tokenization & normalization","Inverted index","Vocabulary statistics"])
    with t1:
        st.markdown("**Original token sequence**");st.code(" · ".join(raw[:250]))
        st.markdown("**Processed token sequence**");st.code(" · ".join(toks[:250]))
        st.dataframe(pd.DataFrame([{"Step":"Tokenization","Effect":"Split text into alphanumeric terms"},{"Step":"Lowercasing","Effect":"Merge uppercase/lowercase variants" if lowercase else "Disabled"},{"Step":"Stop-word removal","Effect":"Remove common function words" if remove_stop else "Disabled"},{"Step":"Hyphen handling","Effect":hyphen},{"Step":"Morphological normalization","Effect":morph}]),use_container_width=True,hide_index=True)
    with t2:
        term=st.selectbox("Select term",vocab,key="inv_term")
        postings=inv.get(term,{})
        st.metric("Documents containing term",len(postings));st.metric("Total term frequency",sum(postings.values()))
        st.dataframe(pd.DataFrame([{"Document":d,"Term frequency":n} for d,n in postings.items()]),use_container_width=True,hide_index=True)
    with t3:
        freq=Counter(t for p in processed.values() for t in p["terms"])
        st.bar_chart(pd.DataFrame(freq.most_common(20),columns=["Term","Frequency"]).set_index("Term"))
        st.dataframe(pd.DataFrame([{"Statistic":"Documents","Value":doc_count},{"Statistic":"Vocabulary size","Value":len(vocab)},{"Statistic":"Total processed tokens","Value":token_count},{"Statistic":"Average tokens/document","Value":round(token_count/max(doc_count,1),2)}]),use_container_width=True,hide_index=True)
    st.subheader("Stemming vs lemmatization experiment")
    st.caption("A transparent corpus-level proxy is shown because no human relevance judgements are supplied with the collection. It measures vocabulary compression and query-term coverage, not precision/recall.")
    test_queries=["retrieval systems","documents indexing","machine learning","process control","database indexes","searching queries","information retrieval"]
    comp=[]
    for norm in ["None","Stemming","Lemmatization"]:
        c={**cfg,"method":norm};ix,_,_,_=build_indexes(docs,c);covered=0;matched=0
        for query in test_queries:
            qt=preprocess(query,**c)[1];found=[t for t in qt if t in ix]
            if found:covered+=1;matched+=len(found)
        comp.append({"Method":norm,"Vocabulary size":len(ix),"Queries with ≥1 match":covered,"Matched query terms":matched,"Query coverage (%)":round(100*covered/len(test_queries),1)})
    st.dataframe(pd.DataFrame(comp),use_container_width=True,hide_index=True)
    st.bar_chart(pd.DataFrame(comp).set_index("Method")[["Vocabulary size","Matched query terms"]])
    st.info("Interpretation must be based on the displayed results. Lower vocabulary size indicates greater conflation; higher query coverage is only a proxy. A labelled query set with relevance judgements is needed to conclude which method improves retrieval quality.")

with C:
    st.header("C. Phrase query processing: Biword vs positional index")
    phrase=st.text_input("Enter a phrase query", "information retrieval system",key="c_phrase")
    if st.button("Compare phrase indexes",type="primary",key="c_compare"):
        qt=preprocess(phrase,**cfg)[1]
        if len(qt)<2:st.warning("Enter a phrase that produces at least two processed terms.")
        else:
            br=phrase_bi(phrase,bi,cfg);pr=phrase_pos(phrase,pos,cfg);fp=sorted(set(br)-set(pr))
            st.code(" → ".join(qt))
            a,b=st.columns(2);a.metric("Biword candidates",len(br));b.metric("Positional exact matches",len(pr))
            st.markdown("**Biword representation**")
            st.dataframe(pd.DataFrame([{"Adjacent pair":f"{u} {v}","Posting documents":len(bi.get(u+" "+v,set())),"Posting list":", ".join(sorted(bi.get(u+" "+v,set()))) or "—"} for u,v in zip(qt,qt[1:])]),use_container_width=True,hide_index=True)
            st.markdown("**Positional representation**")
            st.dataframe(pd.DataFrame([{"Term":t,"Posting list":str({d:pos[t][d] for d in list(pos.get(t,{}))[:10]})} for t in qt]),use_container_width=True,hide_index=True)
            c1,c2=st.columns(2)
            with c1:st.markdown("**Biword result set**");st.dataframe(pd.DataFrame({"Document":br}),use_container_width=True,hide_index=True)
            with c2:st.markdown("**Positional result set**");st.dataframe(pd.DataFrame({"Document":pr}),use_container_width=True,hide_index=True)
            if fp:st.warning("Biword-only candidates (false-positive candidates): "+", ".join(fp))
            elif br==pr:st.success("Both methods agree for this query. Use the controlled example below to observe the false-positive case.")
            st.session_state["phrase_last"]={"query":phrase,"biword":br,"positional":pr,"false_positive":fp}
    with st.expander("Controlled false-positive demonstration",expanded=True):
        demo="data retrieval system retrieval indexing";query="data retrieval indexing";terms=demo.split();pairs={a+" "+b for a,b in zip(terms,terms[1:])};qp=[a+" "+b for a,b in zip(query.split(),query.split()[1:])]
        posmap=defaultdict(list)
        for i,t in enumerate(terms):posmap[t].append(i)
        bi_hit=all(p in pairs for p in qp)
        exact=any(all(start+j in posmap[t] for j,t in enumerate(query.split())) for start in posmap[query.split()[0]])
        st.write("**Document:** `data retrieval system retrieval indexing`  ");st.write("**Query:** `data retrieval indexing`  ");st.write("**Biword pairs:**",qp)
        u,v=st.columns(2);u.metric("Document-level biword intersection","MATCH" if bi_hit else "NO MATCH");v.metric("Exact positional phrase","MATCH" if exact else "NO MATCH")
        st.warning("The two adjacent pairs occur in the same document but at different positions. A simple document-level biword intersection therefore admits a false positive. Positional verification rejects it.")
    st.markdown("**Inference:** Biword postings are useful for candidate generation and two-term phrases. For longer phrases, document-level intersections do not guarantee that all pairs form one continuous occurrence. A positional index checks exact order and offsets, so it provides more accurate phrase matching. A biword index that also stores and verifies positions can avoid this limitation; the false-positive example concerns document-level biword postings.")

with D:
    st.header("D. Dictionary search: Binary Search Tree vs B-tree")
    st.write("Compare dictionary lookup and end-to-end postings retrieval using the same vocabulary and query set. The default uses a median-first insertion order to build a balanced BST, avoiding an accidental worst-case comparison.")
    order=st.selectbox(
        "BST construction strategy",
        ["Balanced BST (median-first; recommended)","Sorted insertion (worst-case skew)","Reverse-sorted insertion (worst-case skew)"],
        index=0,key="d_order"
    )
    sorted_keys=list(vocab)
    if order.startswith("Balanced"):
        keys=balanced_bst_order(sorted_keys)
    elif order.startswith("Reverse"):
        keys=list(reversed(sorted_keys))
    else:
        keys=sorted_keys
    bst=BST(keys);bt=BTree(sorted_keys)
    default_q=[vocab[0],vocab[len(vocab)//4],vocab[len(vocab)//2],vocab[(3*len(vocab))//4],vocab[-1],"retrival","notaword"] if vocab else []
    qtext=st.text_area("Multiple test queries (one per line)","\n".join(default_q),height=120,key="d_queries")
    rounds=st.slider("Benchmark rounds per query",3,15,7,2,key="d_rounds")
    batch_size=st.select_slider("Lookups per timing round",options=[100,250,500,1000,2000],value=500,key="d_batch")
    if order.startswith("Sorted") or order.startswith("Reverse"):
        st.warning("This is an intentional worst-case BST demonstration. Use the balanced BST option for the primary comparison; retain this option to show how insertion order affects an ordinary BST.")
    if st.button("Run BST vs B-tree experiment",type="primary",key="d_run"):
        queries=[]
        for raw_q in qtext.splitlines():
            normalized=preprocess(raw_q,**cfg)[1]
            if normalized:
                queries.append(" ".join(normalized))
        rows=[]
        for q in queries:
            bfound,bvis=bst.search(q);tfound,tvis=bt.search(q)
            if bfound != tfound:
                st.error(f"Index correctness mismatch for query: {q}")
                continue
            # Warm up both structures before timing.
            for _ in range(20):
                bst.search(q);bt.search(q)
            bst_samples=[];bt_samples=[];bst_ret_samples=[];bt_ret_samples=[]
            for _ in range(rounds):
                t0=time.perf_counter_ns()
                for __ in range(batch_size): bst.search(q)
                bst_samples.append((time.perf_counter_ns()-t0)/batch_size/1000)
                t0=time.perf_counter_ns()
                for __ in range(batch_size): bt.search(q)
                bt_samples.append((time.perf_counter_ns()-t0)/batch_size/1000)
                t0=time.perf_counter_ns()
                for __ in range(batch_size):
                    found,_=bst.search(q)
                    postings=inv.get(q,{}) if found else {}
                    _=list(postings.items())
                bst_ret_samples.append((time.perf_counter_ns()-t0)/batch_size/1000)
                t0=time.perf_counter_ns()
                for __ in range(batch_size):
                    found,_=bt.search(q)
                    postings=inv.get(q,{}) if found else {}
                    _=list(postings.items())
                bt_ret_samples.append((time.perf_counter_ns()-t0)/batch_size/1000)
            rows.append({
                "Query":q,"Found":"Yes" if bfound else "No",
                "Documents matched":len(inv.get(q,{})),
                "BST nodes visited":bvis,"B-tree nodes visited":tvis,
                "BST search (µs)":round(float(pd.Series(bst_samples).median()),3),
                "B-tree search (µs)":round(float(pd.Series(bt_samples).median()),3),
                "BST retrieval (µs)":round(float(pd.Series(bst_ret_samples).median()),3),
                "B-tree retrieval (µs)":round(float(pd.Series(bt_ret_samples).median()),3)
            })
        df=pd.DataFrame(rows)
        if not df.empty:
            st.subheader("Per-query experimental results")
            st.dataframe(df,use_container_width=True,hide_index=True)
            agg=pd.DataFrame([
                {"Operation":"Dictionary search","BST median (µs)":df["BST search (µs)"].median(),"B-tree median (µs)":df["B-tree search (µs)"].median()},
                {"Operation":"Search + postings retrieval","BST median (µs)":df["BST retrieval (µs)"].median(),"B-tree median (µs)":df["B-tree retrieval (µs)"].median()}
            ])
            st.subheader("Aggregate results — median across queries")
            c1,c2,c3,c4=st.columns(4)
            c1.metric("BST search (µs)",f"{df['BST search (µs)'].median():.3f}")
            c2.metric("B-tree search (µs)",f"{df['B-tree search (µs)'].median():.3f}")
            c3.metric("BST retrieval (µs)",f"{df['BST retrieval (µs)'].median():.3f}")
            c4.metric("B-tree retrieval (µs)",f"{df['B-tree retrieval (µs)'].median():.3f}")
            st.dataframe(agg,use_container_width=True,hide_index=True)
            st.bar_chart(agg.set_index("Operation"))
            st.subheader("Structural comparison")
            n1,n2,n3=st.columns(3)
            n1.metric("Average BST nodes visited",f"{df['BST nodes visited'].mean():.2f}")
            n2.metric("Average B-tree nodes visited",f"{df['B-tree nodes visited'].mean():.2f}")
            n3.metric("Queries tested",len(df))
            bst_nodes=df["BST nodes visited"].mean();bt_nodes=df["B-tree nodes visited"].mean()
            if order.startswith("Balanced"):
                st.info(f"Inference from this run: the balanced BST visited {bst_nodes:.2f} nodes per query on average, while the B-tree visited {bt_nodes:.2f}. The B-tree groups multiple keys per node, which can reduce tree levels and page accesses. On a small in-memory vocabulary, measured time differences may be small and can vary with machine load; node visits and repeated median timings provide additional evidence.")
            else:
                st.info(f"Insertion order materially affects an ordinary BST. In this deliberate skew demonstration, the BST visited {bst_nodes:.2f} nodes per query on average versus {bt_nodes:.2f} for the B-tree. This is a worst-case illustration, not the fair default comparison.")
            st.caption(f"Timing method: 20 warm-up lookups, {rounds} measured rounds, {batch_size} lookups per round; each displayed time is the median per-lookup duration. Retrieval includes fetching the matching postings list.")
        else:
            st.warning("Enter at least one valid query term.")
    else:
        st.caption("Run the experiment to generate the multi-query results table, timing comparison, node-visit comparison and evidence-based inference.")

with E:
    st.header("E. Tolerant retrieval")
    st.write("All five tolerant-retrieval techniques are implemented below. Each method has its own interactive experiment and displays the candidate terms or matching documents.")
    e1,e2,e3,e4,e5=st.tabs(["1 · Wildcard queries","2 · Spelling correction","3 · Edit distance","4 · K-gram index","5 · Phonetic correction"])
    with e1:
        st.subheader("Wildcard query processing")
        wq=st.text_input("Wildcard pattern ( * = any sequence, ? = one character )","retriev*",key="e_wild")
        if st.button("Run wildcard search",key="e_wild_run"):
            pat="^"+re.escape(wq.lower()).replace(r"\*",".*").replace(r"\?",".")+"$"
            hits=sorted(t for t in vocab if re.fullmatch(pat,t))
            st.metric("Matching vocabulary terms",len(hits))
            st.dataframe(pd.DataFrame([{"Matched term":t,"Documents":len(inv.get(t,{})),"Total term frequency":sum(inv.get(t,{}).values())} for t in hits]),use_container_width=True,hide_index=True)
            st.caption("Wildcard matching expands * and ? patterns against the indexed vocabulary, then shows the documents containing each matched term.")
    with e2:
        st.subheader("Spelling correction (frequency-based)")
        sq=st.text_input("Enter a possibly misspelled word","retrival",key="e_spell")
        max_edits=st.selectbox("Maximum correction radius",[1,2],index=1,key="e_spell_radius")
        if st.button("Suggest spelling corrections",key="e_spell_run"):
            term_freq=Counter()
            for term,postings in inv.items(): term_freq[term]=sum(postings.values())
            suggestions=spelling_suggestions(sq,vocab,term_freq,max_edits)
            if sq.lower() in vocab:
                st.success(f"'{sq}' is already present in the indexed vocabulary.")
            elif suggestions:
                best=suggestions[0]
                st.success(f"Suggested correction: **{best[0]}** (corpus frequency: {best[2]})")
                st.dataframe(pd.DataFrame([{"Suggested term":t,"Edit operations":d,"Corpus frequency":f,"Documents":len(inv.get(t,{}))} for t,d,f in suggestions[:30]]),use_container_width=True,hide_index=True)
            else:
                st.warning("No correction candidate found within the selected radius.")
            st.caption("This is a Norvig-style candidate-generation method: generate one-edit variants (and, if needed, two-edit variants), retain vocabulary terms, and rank by corpus frequency. It differs from the next section, which explicitly measures and displays Levenshtein distance for all terms within a threshold.")
    with e3:
        st.subheader("Edit-distance correction")
        q=st.text_input("Misspelled query term","retrival",key="e_edit");limit=st.slider("Maximum Levenshtein distance",1,4,2,key="e_limit")
        if st.button("Find edit-distance corrections",key="e_edit_run"):
            candidates=sorted([(edit_distance(q,t),t) for t in vocab if edit_distance(q,t)<=limit],key=lambda x:(x[0],x[1]))
            st.metric("Candidates within threshold",len(candidates))
            st.dataframe(pd.DataFrame([{"Candidate":t,"Levenshtein distance":d,"Documents":len(inv.get(t,{}))} for d,t in candidates[:30]]),use_container_width=True,hide_index=True)
            st.caption("Levenshtein distance counts the minimum insertions, deletions and substitutions required to transform the query into a vocabulary term.")
    with e4:
        st.subheader("K-gram index")
        q=st.text_input("Term to resolve using K-grams","retrival",key="e_kg");k=st.selectbox("K value",[2,3,4],index=1,key="e_k")
        if st.button("Search K-gram index",key="e_kg_run"):
            kg_index=defaultdict(set)
            for term in vocab:
                for gram in kgrams(term,k):kg_index[gram].add(term)
            grams=sorted(kgrams(q,k));counts=Counter()
            for gram in grams:
                for term in kg_index.get(gram,set()):counts[term]+=1
            ranked=sorted([(term,n,len(kgrams(q,k)|kgrams(term,k)),edit_distance(q,term)) for term,n in counts.items()],key=lambda x:(-x[1],x[3],x[0]))
            st.write("**Query K-grams:**",grams)
            st.metric("Index K-gram keys",len(kg_index));st.metric("Candidate terms",len(ranked))
            st.dataframe(pd.DataFrame([{"Candidate":t,"Shared K-grams":n,"Edit distance":d,"Jaccard similarity":round(n/u,3) if u else 0} for t,n,u,d in ranked[:30]]),use_container_width=True,hide_index=True)
            st.caption("The K-gram index narrows the vocabulary to terms sharing character n-grams. Edit distance can then rank or verify the reduced candidate set.")
    with e5:
        st.subheader("Phonetic correction (Soundex)")
        q=st.text_input("Phonetically misspelled term","smyth",key="e_sound");code=soundex(q)
        matches=sorted(t for t in vocab if soundex(t)==code)
        st.metric("Soundex code",code);st.metric("Phonetic matches",len(matches))
        st.dataframe(pd.DataFrame([{"Vocabulary term":t,"Soundex":soundex(t),"Documents":len(inv.get(t,{}))} for t in matches]),use_container_width=True,hide_index=True)
        st.caption("Soundex groups English words with similar pronunciation using the first letter and a three-digit consonant code. It is language-dependent and can return false matches.")

with F:
    st.header("F. Retrieval evaluation")
    st.caption("The assignment does not prescribe a separate F task. This section provides an optional, reproducible evaluation interface to support the required experiments and discussion.")
    st.write("Enter a query and manually identify relevant documents from the collection. The app calculates precision, recall and F1 for the current ranked term-frequency search.")
    eq=st.text_input("Evaluation query","information retrieval",key="f_query")
    ranked=Counter()
    for t in preprocess(eq,**cfg)[1]:
        for d,tf in inv.get(t,{}).items():ranked[d]+=tf
    result_docs=[d for d,_ in ranked.most_common(20)]
    relevant=st.multiselect("Select relevant documents (ground-truth labels)",list(docs),key="f_relevant")
    cutoff=st.slider("Evaluate top-k results",1,20,10,key="f_k")
    retrieved=set(result_docs[:cutoff]);rel=set(relevant);tp=len(retrieved&rel)
    precision=tp/len(retrieved) if retrieved else 0;recall=tp/len(rel) if rel else 0;f1=2*precision*recall/(precision+recall) if precision+recall else 0
    a,b,c=st.columns(3);a.metric("Precision@k",f"{precision:.3f}");b.metric("Recall@k",f"{recall:.3f}");c.metric("F1@k",f"{f1:.3f}")
    st.dataframe(pd.DataFrame([{"Rank":i+1,"Document":d,"TF score":s,"Marked relevant":d in rel} for i,(d,s) in enumerate(ranked.most_common(cutoff))]),use_container_width=True,hide_index=True)
    st.warning("These metrics are meaningful only when relevant documents are selected using a defensible relevance judgement. Do not present unlabelled proxy coverage as precision or recall.")

with G:
    st.header("G. Inference and discussion")
    st.markdown("""
**1. Which preprocessing technique improved retrieval quality?**  
Lowercasing consolidates case variants and stop-word removal reduces index size for keyword retrieval. The actual effect depends on the query set; stop-word removal should be applied carefully for exact phrases because removing a word changes token adjacency.

**2. Was stemming or lemmatization better?**  
Use the measured vocabulary and query-coverage table in Part B as preliminary evidence. A definitive conclusion requires a labelled relevance set and precision/recall or another retrieval-quality measure. The built-in morphology functions are lightweight educational implementations, not full linguistic libraries.

**3. Which phrase index was more accurate?**  
The positional index verifies exact term order and adjacency. Document-level biword intersections can produce false-positive candidates for longer phrases when adjacent pairs occur at different locations. A biword index storing positions can add positional verification.

**4. Which tree structure was faster?**  
Report the observed multiple-query medians from Part D. B-trees are height-balanced and generally reduce node/page accesses as dictionaries grow; an unbalanced BST may become skewed. Actual wall-clock results depend on insertion order, corpus size and machine load.

**5. How tolerant was the retrieval model?**  
Edit distance handles insertions, deletions and substitutions; K-grams reduce the candidate vocabulary using character overlap; Soundex supports approximate phonetic matching; wildcard search supports partial patterns. Each technique has language and threshold limitations.

**6. What are the limitations?**  
The corpus may lack human relevance labels; timing measurements on small in-memory data are noisy; the morphology routines are simplified; Soundex is English-oriented; and document extraction depends on file format and optional libraries.

**7. How can the system be improved?**  
Use a larger and more diverse corpus, validated PDF/DOCX parsing, a full Porter/Snowball stemmer and WordNet lemmatizer, BM25 ranking, labelled relevance judgements, MAP/nDCG evaluation, persistent indexes, multilingual tokenization and page-level retrieval benchmarks.
""")
    st.subheader("Submission evidence checklist")
    st.checkbox("At least 50 documents loaded",value=doc_count>=50,disabled=True)
    st.checkbox("Capture genuine screenshots in the BITS Virtual Lab",key="g_check1")
    st.checkbox("Include experimental tables and inferences in the report",key="g_check2")
    st.checkbox("Include README, app.py, requirements and dataset",key="g_check3")
    st.warning("Capture your own screenshots or screen recording while running the app in the BITS Virtual Lab. This application cannot generate evidence of a Virtual Lab session.")

st.sidebar.divider()
st.sidebar.caption(f"Active corpus: {doc_count} documents · {len(vocab):,} indexed terms · Normalization: {morph}")
