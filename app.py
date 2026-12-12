import io, re, zipfile, time, math
from collections import defaultdict, Counter
import streamlit as st

try:
    from nltk.stem import PorterStemmer
    STEMMER = PorterStemmer()
except Exception:
    STEMMER = None

st.set_page_config(page_title="BITS Information Retrieval", layout="wide")
st.title("Information Retrieval System")
st.caption("BITS Pilani | Assignment A–G")

if "docs" not in st.session_state:
    st.session_state.docs = {}

STOP = set("""a an and are as at be been being by can could did do does for from had has have he her him his how i if in into is it its may me might more most my no nor not of on or our out over she should so some than that the their them then there these they this those to too under up very was we were what when where which while who why will with would you your""".split())
TOKEN = re.compile(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*")

def tokens(text, hyphen="split"):
    out=[]
    for x in TOKEN.findall(text.lower()):
        if "-" in x or "'" in x:
            if hyphen=="split": out.extend(y for y in re.split("[-']",x) if y)
            elif hyphen=="join": out.append(re.sub("[-']","",x))
            else: out.append(x)
        else: out.append(x)
    return out

def lemma(w):
    irregular={"children":"child","men":"man","women":"woman","mice":"mouse","went":"go","was":"be","were":"be","is":"be","are":"be","has":"have"}
    if w in irregular: return irregular[w]
    if len(w)>5 and w.endswith("ies"): return w[:-3]+"y"
    if len(w)>5 and w.endswith("ing"):
        x=w[:-3]
        return x[:-1] if len(x)>2 and x[-1]==x[-2] else x
    if len(w)>4 and w.endswith("ed"): return w[:-2]
    if len(w)>4 and w.endswith("es"): return w[:-2]
    if len(w)>3 and w.endswith("s") and not w.endswith("ss"): return w[:-1]
    return w

def process(text, lower=True, stop=False, hyphen="split", norm="none"):
    s=text.lower() if lower else text
    ts=tokens(s,hyphen)
    if stop: ts=[x for x in ts if x not in STOP]
    if norm=="stemming":
        ts=[STEMMER.stem(x) for x in ts] if STEMMER else [lemma(x) for x in ts]
    elif norm=="lemmatization": ts=[lemma(x) for x in ts]
    return ts

def read_bytes(b):
    try:return b.decode("utf-8-sig")
    except UnicodeDecodeError:return b.decode("latin-1",errors="replace")

def add_files(files):
    n=0
    for f in files:
        if f.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                    for m in z.infolist():
                        if m.is_dir() or not m.filename.lower().endswith((".txt",".md",".csv")): continue
                        if any(p.startswith(".") or p=="__MACOSX" for p in m.filename.split("/")): continue
                        name=m.filename.split("/")[-1]; content=read_bytes(z.read(m))
                        if content.strip():
                            key=name; i=2
                            while key in st.session_state.docs:
                                key=f"{name.rsplit('.',1)[0]}_{i}.{name.rsplit('.',1)[-1]}"; i+=1
                            st.session_state.docs[key]=content; n+=1
            except zipfile.BadZipFile: st.error(f"{f.name} is not a valid ZIP.")
        elif f.name.lower().endswith((".txt",".md",".csv")):
            content=read_bytes(f.getvalue())
            if content.strip():
                key=f.name; i=2
                while key in st.session_state.docs: key=f"{f.name}_{i}"; i+=1
                st.session_state.docs[key]=content; n+=1
        else: st.warning(f"Skipped {f.name}: use TXT, MD, CSV or ZIP.")
    return n

def inverted(docs):
    ix=defaultdict(dict)
    for d,ts in docs.items():
        for term,c in Counter(ts).items(): ix[term][d]=c
    return dict(ix)

def search(q,docs,opts):
    qt=process(q,**opts); ix=inverted(docs); scores=defaultdict(float); N=max(1,len(docs))
    for t in qt:
        p=ix.get(t,{})
        if p:
            idf=math.log(1+N/len(p))
            for d,tf in p.items(): scores[d]+=(1+math.log(tf))*idf
    return qt,sorted(scores.items(),key=lambda x:(-x[1],x[0]))

def biword(q,docs):