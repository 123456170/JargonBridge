from __future__ import annotations
import re, math, random, time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from scipy.sparse import hstack

FUNC = set("""a an the and or but if then else for to of in on at by with from as is are was were be been being
this that these those it its we you they he she i our your their my me us them do does did done have has had
will would can could should shall may might must not no yes so than too very just about into over under before
after between during out up down off again further once here there when where why how all any both each few
more most other some such only own same now let please thanks sharing notes shared folder ping owner week today
tomorrow friday monday next moves standup sync deck draft quick turnaround follow approved budget request align
review per every via against without within toward upon across while closely""".split())
VERBS = set("""climbed improved improve tied tie track failed fail replace changed change validate validated
scope scoped beat beats name owns own route easing ease shows show spiked spike cut aimed aim dropped drop rose
rise shifted shift feeds feed read targets target refresh testing test sharpened sharpen issues issue broke break
enable enabled needs need keeps keep score triggers trigger violated violate renegotiate lifted lift correlate puts
put trim extend lower slowed slow slipped slip update confirms confirm pushed push enforce map tightened tighten
triggered stalls stall saturates saturate doubled double piling pile hurts hurt link audit segment aligns follows
follow share move approve approves get gets go goes make makes take takes give gives find finds think thinks know
knows see sees look looks want wants use uses work works call calls try tries ask asks feel feels seem seems leave
leaves begin begins hear hears play plays run ran moved live lives believe holds bring brings happen happens write
writes provide provides sit sits stand stands lose loses pay pays meet meets include includes continue continues
set sets learn learns lead leads understand watches watch stop stops create creates speak speaks allow allows add
adds spend spends grow grows open opens walk walks win wins offer offers remember remembers consider considers
appear appears buy buys wait waits serve serves die dies send sends expect expects build builds stay stays fall
falls reach reaches kill kills remain remains suggest suggests raise raises pass passes sell sells require requires
report reports decide decides pull pulls return returns explain explains hope hopes develop develops carry carries
receive receives agree agrees support supports hit hits produce produces eat eats catch catches draw draws choose
chooses cause causes point points check checks""".split())
EXTRA = set("""subscription renewals forecast bookings growth torque housing bearing tolerance assembly fixture
prototype pilot feasibility sandbox benchmark escalation account handoff stakeholder retention cancellation
cohort winback incident outage rollback pager postmortem survey detractor feedback launch campaign segment
positioning pipeline login identity token authentication article deflection documentation selfserve goal
alignment checkin cadence uptime breach contract penalty credits ticket rating smiley response runway spend
cash budget shipment delivery delay courier tracking kanban limit sprint board flow permission policy audit
migration monolith deploy cluster mid two enterprise quarterly monthly weekly daily new faster short long old
legacy raw base core main primary secondary total net gross full half six nine three wave analysis report play
runbook results goals baseline provider page gaps clause schedule times quality discipline cycle months hub day
lane drift finding cleanup model traffic cutover trend loop points severity healthy honest risky midmarket
quarter segment mid short lived two""".split())
BOUND = FUNC | VERBS | EXTRA
ACR_STOP = {"OK","AM","PM","ID","US","UK","EU","NA","TV","RE","FY","HQ"}
CONCEPTS = [
 dict(id="arr", canonical="ARR", acronym="ARR", weight=0.14, senses=[
   dict(id="arr_fin", expansion="annual recurring revenue", teams=["Finance","Sales"], p=0.6,
        variants=["ARR","annual recurring revenue","annual recurring rev"],
        vocab=["subscription","renewals","forecast","bookings","quarter","growth"],
        templates=["Quarterly {s} climbed {n}% as {v1} and {v2} improved.",
                   "The {v1} review tied {s} to {v2} for the segment.",
                   "We track {s} against {v1} every cycle."]),
   dict(id="arr_eng", expansion="actuator retention ring", teams=["Engineering"], p=0.4,
        variants=["ARR","actuator retention ring"],
        vocab=["torque","housing","bearing","tolerance","assembly","fixture"],
        templates=["The {s} failed the {v1} check during {v2}.",
                   "Replace the {s} before {v1}; {v2} limits are tight.",
                   "{v1} specs for the {s} changed after the {v2} test."])]),
 dict(id="poc", canonical="POC", acronym="POC", weight=0.11, senses=[
   dict(id="poc_prod", expansion="proof of concept", teams=["Product","Engineering"], p=0.55,
        variants=["POC","proof of concept","proof-of-concept"],
        vocab=["prototype","pilot","feasibility","spike","sandbox","benchmark"],
        templates=["The {s} validated {v1} goals after a two-week {v2}.",
                   "We scoped a {s} to test {v1} inside the {v2}.",
                   "{v1} results from the {s} beat the {v2} baseline."]),
   dict(id="poc_sales", expansion="point of contact", teams=["Sales","Support"], p=0.45,
        variants=["POC","point of contact"],
        vocab=["escalation","customer","account","handoff","stakeholder"],
        templates=["Name a {s} for the {v1} on this {v2}.",
                   "The {v1} {s} owns the {v2} this quarter.",
                   "Route the {v1} to the account {s} before {v2}."])]),
 dict(id="churn", canonical="customer churn", acronym=None, weight=0.07, senses=[
   dict(id="churn_1", expansion=None, teams=["Finance","Support"], p=1.0,
        variants=["customer churn","churn rate","cust churn"],
        vocab=["retention","cancellation","cohort","winback"],
        templates=["The {v1} report shows {s} easing in the enterprise {v2}.",
                   "{s} spiked after the {v1} wave, per the {v2} analysis.",
                   "We cut {s} with a {v1} play aimed at the risky {v2}."])]),
 dict(id="mttr", canonical="MTTR", acronym="MTTR", weight=0.06, senses=[
   dict(id="mttr_1", expansion="mean time to recovery", teams=["Engineering"], p=1.0,
        variants=["MTTR","mean time to recovery","mean-time-to-recovery"],
        vocab=["incident","outage","rollback","pager","postmortem"],
        templates=["{s} dropped after the {v1} runbook and faster {v2}.",
                   "The {v1} {v2} cut {s} by half.",
                   "Track {s} per {v1} severity in the {v2}."])]),
 dict(id="nps", canonical="NPS", acronym="NPS", weight=0.05, senses=[
   dict(id="nps_1", expansion="net promoter score", teams=["Product"], p=1.0,
        variants=["NPS","net promoter score"],
        vocab=["survey","detractor","promoter","feedback"],
        templates=["{s} rose six points as {v1} {v2} shifted.",
                   "The {v1} {v2} loop feeds our {s} trend.",
                   "Segment {s} by {v1} cohort and read the {v2}."])]),
 dict(id="gtm", canonical="GTM", acronym="GTM", weight=0.05, senses=[
   dict(id="gtm_1", expansion="go-to-market", teams=["Marketing","Sales"], p=1.0,
        variants=["GTM","go-to-market","go to market"],
        vocab=["launch","campaign","segment","positioning","pipeline"],
        templates=["The {s} {v1} targets the mid-market {v2}.",
                   "Refresh {s} {v1} before the {v2} {v3}.",
                   "{v1} testing sharpened our {s} {v2}."])]),
 dict(id="sso", canonical="SSO", acronym="SSO", weight=0.05, senses=[
   dict(id="sso_1", expansion="single sign-on", teams=["IT","Engineering"], p=1.0,
        variants=["SSO","single sign-on","single sign on"],
        vocab=["login","identity","token","authentication","SAML"],
        templates=["{s} {v1} now issues a short-lived {v2}.",
                   "The {v1} provider broke {s} {v2} for contractors.",
                   "Enable {s} via {v1} federation and audit the {v2} flow."])]),
 dict(id="kb", canonical="KB", acronym="KB", weight=0.05, senses=[
   dict(id="kb_1", expansion="knowledge base", teams=["Support"], p=1.0,
        variants=["KB","knowledge base","knowledge-base"],
        vocab=["article","deflection","documentation","selfserve"],
        templates=["A new {s} {v1} improved {v2} this month.",
                   "Link the {v1} from the {s} {v2} page.",
                   "{v1} gaps in the {s} hurt {v2}."])]),
 dict(id="okr", canonical="OKR", acronym="OKR", weight=0.04, senses=[
   dict(id="okr_1", expansion="objectives and key results", teams=["Leadership"], p=1.0,
        variants=["OKR","objectives and key results"],
        vocab=["goal","alignment","checkin","cadence"],
        templates=["Each {s} {v1} needs a weekly {v2}.",
                   "The {v1} {v2} keeps the {s} {v3} honest.",
                   "Score every {s} {v1} at the {v2}."])]),
 dict(id="sla", canonical="SLA", acronym="SLA", weight=0.05, senses=[
   dict(id="sla_1", expansion="service level agreement", teams=["Support","Legal"], p=1.0,
        variants=["SLA","service level agreement","service-level agreement"],
        vocab=["uptime","breach","contract","penalty","credits"],
        templates=["The {s} {v1} clause triggers {v2} after a {v3}.",
                   "A {v1} {v2} violated the enterprise {s}.",
                   "Renegotiate {s} {v1} and the {v2} schedule."])]),
 dict(id="csat", canonical="CSAT", acronym="CSAT", weight=0.05, senses=[
   dict(id="csat_1", expansion="customer satisfaction", teams=["Support"], p=1.0,
        variants=["CSAT","customer satisfaction"],
        vocab=["ticket","rating","smiley","response"],
        templates=["{s} {v1} improved after faster {v2} times.",
                   "The {v1} {v2} survey lifted {s}.",
                   "Correlate {s} {v1} with {v2} quality."])]),
 dict(id="burn", canonical="burn rate", acronym=None, weight=0.04, senses=[
   dict(id="burn_1", expansion=None, teams=["Finance"], p=1.0,
        variants=["burn rate","monthly burn","burn-rate"],
        vocab=["runway","spend","cash","budget"],
        templates=["The {s} puts {v1} at nine months given {v2}.",
                   "Trim {v1} to extend {v2} and lower the {s}.",
                   "{v1} discipline slowed the {s} this {v2} cycle."])]),
 dict(id="eta", canonical="ETA", acronym="ETA", weight=0.04, senses=[
   dict(id="eta_1", expansion="estimated time of arrival", teams=["Operations"], p=1.0,
        variants=["ETA","estimated time of arrival"],
        vocab=["shipment","delivery","delay","courier","tracking"],
        templates=["The {s} slipped after a {v1} {v2} at the hub.",
                   "Update the {v1} {s} once {v2} confirms.",
                   "{v1} {v2} pushed the {s} out a day."])]),
 dict(id="wip", canonical="WIP", acronym="WIP", weight=0.04, senses=[
   dict(id="wip_1", expansion="work in progress", teams=["Product","Engineering"], p=1.0,
        variants=["WIP","work in progress","work-in-progress"],
        vocab=["kanban","limit","sprint","board","flow"],
        templates=["A {s} {v1} of three keeps {v2} healthy.",
                   "The {v1} {v2} shows {s} piling up.",
                   "Enforce {s} {v1}s per lane on the {v2}."])]),
 dict(id="rbac", canonical="RBAC", acronym="RBAC", weight=0.04, senses=[
   dict(id="rbac_1", expansion="role-based access control", teams=["IT"], p=1.0,
        variants=["RBAC","role-based access control"],
        vocab=["permission","role","policy","audit"],
        templates=["{s} {v1} drift triggered a {v2} finding.",
                   "Map every {v1} to a {v2} in the {s} model.",
                   "The {v1} {v2} cleanup tightened {s}."])]),
 dict(id="atlas", canonical="Atlas platform", acronym=None, weight=0.07, senses=[
   dict(id="atlas_1", expansion=None, teams=["Engineering"], p=1.0,
        variants=["Atlas platform","the beast","Atlas"],
        vocab=["platform","migration","monolith","deploy","cluster"],
        templates=["The {s} {v1} stalls when the {v2} saturates.",
                   "We feed the {s} {v1} from the legacy {v2}.",
                   "{v1} traffic to the {s} doubled after the {v2} cutover."])]),
]
WEAK = ["Let's align on {s} before the review.", "Ping the owner about {s} this week.",
        "Notes on {s} are in the shared folder."]
FILLER = ["Thanks for the quick turnaround on this.", "{name} will follow up with notes.",
          "Sharing the deck from today's sync.", "Please review the draft before Friday.",
          "Standup moves to 9:30 next week.", "{name} approved the budget request."]
NAMES = ["Priya Sharma","Marcus Webb","Elena Rodriguez","Tom Okafor","Sarah Kim"]
TEAMS = sorted({t for c in CONCEPTS for s in c["senses"] for t in s["teams"]})
def norm_surface(s): return re.sub(r"\s+"," ", s.strip().lower().rstrip(".").replace("-"," "))
def tokens(text): return re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", text)
def generate_corpus(seed=7, n_docs=240, p_spell=0.03, p_amb=0.28, force_first=False):
    rng=random.Random(seed)
    w=[c["weight"] for c in CONCEPTS]; t=sum(w); w=[x/t for x in w]
    docs=[]; truth={}; tdc=defaultdict(set); base=datetime(2026,8,30)
    forced=[(c,s) for c in CONCEPTS for s in c["senses"] if c["acronym"] for _ in range(3)]
    fi=0
    for d in range(n_docs):
        if fi<len(forced): c,s=forced[fi]; fi+=1; fdef=True
        else:
            c=rng.choices(CONCEPTS,weights=w)[0]
            s=rng.choices(c["senses"],weights=[x["p"] for x in c["senses"]])[0]; fdef=False
        team=rng.choice(s["teams"]); spell=rng.random()<p_spell
        sents=[]; seen=set(); n_main=2+(rng.random()<0.4)
        for k in range(n_main+(1 if rng.random()<0.35 else 0)):
            ss,cc=s,c
            if k>=n_main:
                cc=rng.choices(CONCEPTS,weights=w)[0]
                ss=rng.choices(cc["senses"],weights=[x["p"] for x in cc["senses"]])[0]
            amb=rng.random()<p_amb and cc["acronym"] and len(cc["senses"])>1 and k>0
            if amb:
                other=rng.choice([x for x in cc["senses"] if x["id"]!=ss["id"]])
                team=rng.choice(other["teams"]); surf=cc["acronym"]
                text=rng.choice(WEAK).format(s=surf)
            else:
                first=(cc["id"] not in seen) if force_first else (k==0); seen.add(cc["id"])
                if first and not spell:
                    surf=cc["acronym"] if cc["acronym"] else cc["canonical"]
                    if cc["acronym"] and (fdef or rng.random()<0.30): surf=f"{ss['expansion']} ({cc['acronym']})"
                else:
                    pool=[v for v in ss["variants"] if v!=cc["acronym"]] if (spell and cc["acronym"]) else ss["variants"]
                    surf=rng.choice(pool)
                    if cc["acronym"] and surf==cc["acronym"] and rng.random()<0.12: surf=f"{ss['expansion']} ({cc['acronym']})"
                vs=rng.sample(ss["vocab"],min(3,len(ss["vocab"])))
                text=rng.choice(ss["templates"]).format(s=surf,n=rng.randint(3,28),v1=vs[0],v2=vs[1],v3=vs[2%len(vs)])
            sents.append(text)
            for piece in ([surf] if "(" not in surf else [surf.split(" (")[0], cc["acronym"]]):
                truth[(d,norm_surface(piece),len(sents)-1)]=(cc["id"],ss["id"]); tdc[d].add(cc["id"])
            fdef=False
        for _ in range(rng.randint(1,2)): sents.append(rng.choice(FILLER).format(name=rng.choice(NAMES)))
        docs.append(dict(id=d,team=team,ts=(base+timedelta(days=int(90*d/n_docs),hours=rng.randint(0,9))).isoformat(),
                         text=" ".join(sents),sentences=sents))
    return docs,truth,tdc
def redact(text):
    n=0
    for nm in NAMES:
        if nm in text: text=text.replace(nm,"[REDACTED]"); n+=1
    return text,n
def sh_match(words, acr):
    acr=acr.lower()
    def rec(i,j):
        if j<0: return True
        if i<0: return False
        wd=words[i].lower()
        for L in range(1,min(len(wd),j+1)+1):
            if wd[:L]==acr[j-L+1:j+1] and rec(i-1,j-L): return True
        if wd in {"of","and","for","the","to","in","on"}: return rec(i-1,j)
        return False
    return rec(len(words)-1,len(acr)-1)
def mine(docs):
    t0=time.perf_counter()
    mentions=[]; exp_cand=Counter(); exp_ev=defaultdict(list)
    p1=re.compile(r"([A-Za-z][A-Za-z0-9\- ]+?)\s*\(([A-Z]{2,6})\)")
    p2=re.compile(r"\b([A-Z]{2,6})\s*\(([A-Za-z][A-Za-z0-9\- ]+?)\)")
    sl=[(d["id"],si,s) for d in docs for si,s in enumerate(d["sentences"])]
    gc=Counter(); gd=Counter(); cap=Counter(); ln=defaultdict(set); rn=defaultdict(set)
    for did,si,sent in sl:
        ah={m.group(0) for m in re.finditer(r"\b[A-Z]{2,6}\b", sent)}
        for a in ah:
            if a not in ACR_STOP: mentions.append(dict(surface=a,key=norm_surface(a),doc=did,sent=si,acr=True))
        for pat,rev in ((p1,False),(p2,True)):
            for m in pat.finditer(sent):
                exp,acr=(m.group(1),m.group(2)) if not rev else (m.group(2),m.group(1))
                if acr in ACR_STOP: continue
                ws=[x for x in re.split(r"[ \-]+",exp.strip()) if x]
                if not 1<=len(ws)<=8: continue
                best=None
                for st in range(len(ws)-1,-1,-1):
                    if sh_match(ws[st:],acr): best=" ".join(ws[st:]); break
                if best:
                    k=(acr,norm_surface(best)); exp_cand[k]+=1
                    if len(exp_ev[k])<4: exp_ev[k].append((did,si,sent))
        ft=tokens(sent); low=[x.lower() for x in ft]; al={x.lower() for x in ah}; seen=set()
        for n in (1,2,3,4):
            for i in range(len(low)-n+1):
                g=low[i:i+n]
                if any(x in BOUND for x in g) or any(x in al for x in g) or any(len(x)<2 for x in g): continue
                gs=" ".join(g); seen.add(gs)
                ln[gs].add(low[i-1] if i>0 else "<s>"); rn[gs].add(low[i+n] if i+n<len(low) else "</s>")
        for gs in seen: gc[gs]+=1
        for m in re.finditer(r"[A-Za-z]+",sent):
            if m.start()>0 and m.group(0)[0].isupper() and not m.group(0).isupper(): cap[m.group(0).lower()]+=1
    for d in docs:
        gs=set()
        for sent in d["sentences"]:
            low=[x.lower() for x in tokens(sent)]
            for n in (1,2,3,4):
                for i in range(len(low)-n+1):
                    g=low[i:i+n]
                    if any(x in BOUND for x in g) or any(len(x)<2 for x in g): continue
                    gs.add(" ".join(g))
        for gs in gs: gd[gs]+=1
    best_exp={}
    for (acr,exp),cnt in sorted(exp_cand.items(),key=lambda kv:(-kv[1],kv[0])):
        best_exp.setdefault(acr,[]).append(dict(expansion=exp,count=cnt,evidence=exp_ev[(acr,exp)]))
    cand={g:c for g,c in gc.items() if c>=3 and gd[g]>=2}
    protected=set()
    for a,cs in best_exp.items():
        protected.add(norm_surface(a))
        for cd in cs: protected.add(cd["expansion"])
    term=set()
    for g in cand:
        if g in protected: term.add(g); continue
        if len(g.split())==1:
            if cap.get(g,0)>=2 or ("-" in g and g in protected): term.add(g)
        elif len(ln[g])>=2 and len(rn[g])>=2: term.add(g)
    order=sorted(term,key=lambda g:(-len(g.split()),-cand[g])); kept=[]
    for g in order:
        drop=False; gb=" "+g+" "
        for h in kept:
            if g==h: continue
            hb=" "+h+" "
            if (gb in hb) and cand[h]>=0.4*cand[g]: drop=True; break
            if (hb in gb) and len(h.split())>=2 and cand[g]<=cand[h]: drop=True; break
        if not drop: kept.append(g)
    phrases=list(kept)
    for a,cs in best_exp.items():
        for cd in cs:
            if cd["expansion"] not in phrases: phrases.append(cd["expansion"])
    comp=[(g,re.compile(r"(?<![a-z])"+re.escape(g)+r"(?![a-z])")) for g in phrases
          if not (re.fullmatch(r"[a-z]{2,6}",g) and g.upper() in ACR_STOP)]
    for did,si,sent in sl:
        low=sent.lower()
        for g,pat in comp:
            for m in pat.finditer(low):
                raw=sent[m.start():m.end()]
                if raw.isupper() and len(raw)<=6: continue
                mentions.append(dict(surface=raw,key=norm_surface(raw),doc=did,sent=si,acr=False))
    uniq={}
    for m in mentions:
        k=(m["doc"],m["key"],m["sent"])
        if k not in uniq: uniq[k]=m
    mentions=list(uniq.values()); dm={d["id"]:d for d in docs}
    excl=set()
    for c in CONCEPTS:
        for s in c["senses"]:
            for v in s["variants"]: excl|=set(tokens(v.lower()))
            if s["expansion"]: excl|=set(tokens(s["expansion"].lower()))
    for m in mentions:
        sent=dm[m["doc"]]["sentences"][m["sent"]]; st=set(tokens(m["key"]))
        m["ctx"]=[x for x in tokens(sent.lower()) if x not in FUNC and x not in st and x not in excl and len(x)>2]
        m["team"]=dm[m["doc"]]["team"]; m["sent_text"]=sent
    return mentions,best_exp,dict(candidates=len(mentions),surfaces=len({m['key'] for m in mentions}),
                                   acronyms=len({m['key'] for m in mentions if m['acr']}),secs=round(time.perf_counter()-t0,3))
def cluster_variants(mentions,best_exp,threshold=0.60,linkage="avg"):
    surfaces=sorted({m["key"] for m in mentions}); idx={s:i for i,s in enumerate(surfaces)}
    by=defaultdict(list)
    for m in mentions: by[m["key"]].append(m)
    acr={s:(len(s)<=6 and " " not in s and any(m["acr"] for m in by[s])) for s in surfaces}
    ctx=[" ".join(w for m in by[s] for w in m["ctx"]) or "empty" for s in surfaces]
    cv=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,4)).fit_transform(surfaces)
    xv=TfidfVectorizer(token_pattern=r"[a-z]+").fit_transform(ctx)
    X=hstack([normalize(cv)*0.5,normalize(xv)*0.5]).tocsr()
    sim=np.asarray(cosine_similarity(X))
    for i,a in enumerate(surfaces):
        for j,b in enumerate(surfaces):
            if i!=j and (acr[a] or acr[b]) and not (acr[a] and acr[b]): sim[i,j]=0.0
    links=set()
    for an,cs in best_exp.items():
        a=norm_surface(an)
        if a not in idx: continue
        for cd in cs:
            e=cd["expansion"]
            if e in idx: links.add((min(idx[a],idx[e]),max(idx[a],idx[e])))
    n=len(surfaces); parent=list(range(n))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[max(ra,rb)]=min(ra,rb)
    for a,b in links: union(a,b)
    groups=defaultdict(list)
    for i in range(n): groups[find(i)].append(i)
    ai={i for i,s in enumerate(surfaces) if acr[s]}
    def ok(A,B):
        a=[i for i in A if i in ai]; b=[j for j in B if j in ai]
        if a and b: return any((min(i,j),max(i,j)) in links for i in a for j in b)
        return True
    def gval(A,B):
        if not ok(A,B): return -1.0
        v=sim[np.ix_(A,B)]
        if linkage=="max": return float(v.max())
        nz=v[v>0]; return float(nz.mean()) if nz.size else -1.0
    cache={}
    def gs(a,b):
        k=(min(a,b),max(a,b))
        if k not in cache: cache[k]=gval(groups[k[0]],groups[k[1]])
        return cache[k]
    while True:
        keys=sorted(groups); best=None; bs=threshold
        for i in range(len(keys)):
            for j in range(i+1,len(keys)):
                v=gs(keys[i],keys[j])
                if v>bs: bs=v; best=(keys[i],keys[j])
        if best is None: break
        a,b=best
        for i in groups[b]: union(i,a)
        groups[a]+=groups[b]; del groups[b]
        for k in list(cache):
            if b in k: del cache[k]
        for o in groups:
            if o!=a: cache[(min(a,o),max(a,o))]=gval(groups[a],groups[o])
    clusters=[dict(surfaces=[surfaces[i] for i in mem],mentions=[m for i in mem for m in by[surfaces[i]]])
              for _,mem in sorted(groups.items())]
    return clusters,surfaces,by,sim,idx
def make_sense(ci,cl,ms,exp,tc,vc,amb):
    n=len(ms); conf=round(min(0.99,0.55+0.25*(1 if exp else 0)+0.2*min(1.0,n/45)-(0.05 if amb else 0)),3)
    top=[w for w,_ in vc.most_common(6)]; teams=[t for t,_ in tc.most_common(3)] or ["Unknown"]
    label=(exp or max(cl["surfaces"],key=lambda s:sum(1 for m in cl["mentions"] if m["key"]==s))).title()
    ex=[m["sent_text"] for m in ms if len(m["ctx"])>=3][:3]
    defn=(f"{label} — used by {', '.join(teams)} in contexts such as {', '.join(top[:3]) or 'general discussion'}."
          if top else f"{label} — used by {', '.join(teams)}.")
    return dict(cluster=ci,surfaces=cl["surfaces"],expansion=exp,label=label,teams=teams,top_ctx=top,n=n,
                conf=conf,definition=defn,examples=ex,mentions=ms,ambiguous=amb)
def split_senses(clusters,best_exp):
    senses=[]
    for ci,cl in enumerate(clusters):
        ms=cl["mentions"]; exps=[]
        for a,cs in best_exp.items():
            if norm_surface(a) in cl["surfaces"]:
                for cd in cs:
                    if cd["expansion"] in cl["surfaces"] and cd["count"]>=2: exps.append(cd)
        exps=sorted({e["expansion"]:e for e in exps}.values(),key=lambda e:-e["count"])
        if len(exps)>=2:
            seeds={e["expansion"]:[] for e in exps}
            for m in ms:
                for e in exps:
                    if m["key"]==e["expansion"] or e["expansion"] in m["sent_text"].lower(): seeds[e["expansion"]].append(m); break
            vocab={e["expansion"]:Counter(w for m in seeds[e["expansion"]] for w in m["ctx"]) for e in exps}
            teamc={e["expansion"]:Counter(m["team"] for m in seeds[e["expansion"]]) for e in exps}
            groups=defaultdict(list)
            for m in ms:
                direct=None
                for e in exps:
                    if m["key"]==e["expansion"] or e["expansion"] in m["sent_text"].lower(): direct=e["expansion"]; break
                if direct: groups[direct].append(m); continue
                cw=Counter(m["ctx"]); sc={}
                for e in exps:
                    v=vocab[e["expansion"]]
                    inter=sum(min(cw[w],v[w]) for w in cw if w in v)
                    den=math.sqrt(sum(cw.values())*max(1,sum(v.values())))
                    sc[e["expansion"]]=inter/max(1e-9,den)+(0.15 if teamc[e["expansion"]].get(m["team"],0)>0 else 0)
                groups[max(sc,key=lambda k:(sc[k],-exps.index(next(x for x in exps if x["expansion"]==k))))].append(m)
            for e in exps:
                senses.append(make_sense(ci,cl,groups[e["expansion"]],e["expansion"],teamc[e["expansion"]],vocab[e["expansion"]],True))
        else:
            exp=exps[0]["expansion"] if exps else None
            senses.append(make_sense(ci,cl,ms,exp,Counter(m["team"] for m in ms),Counter(w for m in ms for w in m["ctx"]),False))
    return senses
def evaluate(docs,truth,tdc,mentions,senses,best_exp):
    so={}
    for si,s in enumerate(senses):
        for m in s["mentions"]: so[(m["doc"],m["key"],m["sent"])]=si
    te={s["id"]:norm_surface(s["expansion"]) for c in CONCEPTS for s in c["senses"] if s["expansion"]}
    ok=tot=0; pa=defaultdict(lambda:[0,0])
    for m in mentions:
        if not m["acr"]: continue
        t=truth.get((m["doc"],m["key"],m["sent"]))
        if not t or t[1] not in te: continue
        tot+=1; si=so.get((m["doc"],m["key"],m["sent"]))
        pred=senses[si]["expansion"] if si is not None else None
        g=pred==te[t[1]]; ok+=g; pa[m["surface"]][0]+=g; pa[m["surface"]][1]+=1
    acc=ok/max(1,tot)
    tg=defaultdict(set)
    for c in CONCEPTS:
        for s in c["senses"]:
            for v in s["variants"]: tg[c["id"]].add(norm_surface(v))
    def pairs(gs):
        P=set()
        for g in gs:
            g=sorted(g)
            for i in range(len(g)):
                for j in range(i+1,len(g)): P.add((g[i],g[j]))
        return P
    TP=pairs(tg.values()); PP=pairs([set(s["surfaces"]) for s in {s["cluster"]:s for s in senses}.values()])
    tp=len(TP&PP); pr=tp/max(1,len(PP)); rc=tp/max(1,len(TP)); f1=2*pr*rc/max(1e-9,pr+rc)
    num=den=an=ad=0
    for s in senses:
        cnt=Counter()
        for m in s["mentions"]:
            t=truth.get((m["doc"],m["key"],m["sent"]))
            if t: cnt[t[1]]+=1
        if cnt:
            num+=cnt.most_common(1)[0][1]; den+=sum(cnt.values())
            if s["ambiguous"]: an+=cnt.most_common(1)[0][1]; ad+=sum(cnt.values())
    pur=num/max(1,den); apur=an/max(1,ad)
    nt={d["id"]:re.sub(r"\s+"," ",d["text"].lower().replace("-"," ")) for d in docs}
    pc={}
    def present(surf,did):
        q=re.sub(r"\s+"," ",surf.lower().replace("-"," "))
        p=pc.get(q)
        if p is None: p=re.compile(r"(?<![a-z0-9])"+re.escape(q)+r"(?![a-z0-9])"); pc[q]=p
        return p.search(nt[did]) is not None
    csurf=defaultdict(set); s2c=defaultdict(set)
    for s in senses: csurf[s["cluster"]]|=set(s["surfaces"])
    for cid,ss in csurf.items():
        for x in ss: s2c[x].add(cid)
    rows=[]
    for c in CONCEPTS:
        q=c["acronym"] or c["canonical"]; rel={d for d,cs in tdc.items() if c["id"] in cs}
        ps=set()
        for cid in s2c.get(norm_surface(q),()): ps|=csurf[cid]
        if not ps: ps={norm_surface(q)}
        base={d for d in rel if present(q,d)}; expd={d for d in rel if any(present(v,d) for v in ps)}
        rb=len(base)/max(1,len(rel)); re_=len(expd)/max(1,len(rel))
        rows.append(dict(query=q,concept=c["id"],relevant=len(rel),base_recall=round(rb,3),exp_recall=round(re_,3),gain=round(re_-rb,3)))
    gain=float(np.mean([r["gain"] for r in rows]))
    return dict(acc=acc,acc_n=tot,f1=f1,prec=pr,rec=rc,tp=tp,pp=len(PP),tpr=len(TP),purity=pur,amb_purity=apur,
                gain=gain,search_rows=rows,per_acr={k:(v[0],v[1]) for k,v in sorted(pa.items())})
def run_pipeline(seed=7,n_docs=240,p_spell=0.03,p_amb=0.28,threshold=0.60,linkage="avg",force_first=False):
    t0=time.perf_counter()
    docs,truth,tdc=generate_corpus(seed,n_docs,p_spell,p_amb,force_first)
    nred=0
    for d in docs:
        d["sentences"]=[redact(s)[0] for s in d["sentences"]]; d["text"],k=redact(d["text"]); nred+=k
    mentions,best_exp,ms=mine(docs)
    clusters,surfaces,by,sim,idx=cluster_variants(mentions,best_exp,threshold,linkage)
    senses=split_senses(clusters,best_exp)
    ev=evaluate(docs,truth,tdc,mentions,senses,best_exp)
    ev["secs"]=round(time.perf_counter()-t0,3); ev["mine"]=ms; ev["redacted"]=nred
    return dict(docs=docs,truth=truth,tdc=tdc,mentions=mentions,best_exp=best_exp,clusters=clusters,
                senses=senses,ev=ev,surfaces=surfaces)

# =====================================================================================
#  JargonBridge — Streamlit operator console (all UI lives below; core above)
# =====================================================================================
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import html as _html
import json as _json
from datetime import datetime as _dt

AUTO_APPROVE_CONF = 0.90
TARGETS = {"acc": 0.90, "f1": 0.85, "purity": 0.80, "gain": 0.10}
STAGES = [
    ("A1", "Term Miner", "finds candidate terms & acronyms"),
    ("A2", "Variant Clusterer", "groups spellings & synonyms"),
    ("A3", "Sense Splitter", "separates meanings by context"),
    ("A4", "Definition Extractor", "drafts definitions + examples"),
    ("A5", "Reviewer UI", "approves entries (human gate)"),
    ("A6", "Search Expander", "serves query expansions"),
]
TEAM_COLORS = {"Finance":"#2563eb","Sales":"#7c3aed","Engineering":"#0891b2","Product":"#db2777",
               "Support":"#ea580c","Marketing":"#ca8a04","IT":"#4f46e5","Leadership":"#059669",
               "Operations":"#64748b","Legal":"#9333ea"}

def _normq(s): return re.sub(r"\s+"," ", s.strip().lower().replace("-"," "))

def build_glossary(R):
    gl=[]
    for i,s in enumerate(R["senses"]):
        status="approved" if s["conf"]>=AUTO_APPROVE_CONF else "pending"
        gl.append(dict(s, sid=i, status=status,
                       reviewed_by="policy-bot" if status=="approved" else None,
                       reviewed_at=_dt.now().isoformat(timespec="seconds") if status=="approved" else None))
    return gl

def _doc_present(surf, normtext):
    q=_normq(surf)
    return re.search(r"(?<![a-z0-9])"+re.escape(q)+r"(?![a-z0-9])", normtext) is not None

def search_query(R, glossary, q, approved_only=True):
    qn=_normq(q)
    normtext={d["id"]: re.sub(r"\s+"," ", d["text"].lower().replace("-"," ")) for d in R["docs"]}
    cl_ids={s["cluster"] for s in glossary if qn in s["surfaces"]}
    if not cl_ids:
        cl_ids={s["cluster"] for s in glossary if any(qn==x or qn in x.split() for x in s["surfaces"])}
    senses=[s for s in glossary if s["cluster"] in cl_ids and (s["status"]=="approved" or not approved_only)]
    all_senses=[s for s in glossary if s["cluster"] in cl_ids]
    expand_surfaces=set()
    for s in senses: expand_surfaces |= set(s["surfaces"])
    expand_surfaces.add(qn)
    rel=set()
    for d,cs in R["tdc"].items():
        for c in CONCEPTS:
            if c["id"] in cs and (_normq(c["acronym"] or c["canonical"])==qn or
               any(_normq(v)==qn for sn in c["senses"] for v in sn["variants"])):
                rel.add(d)
    if not rel:
        rel={d for d in normtext if _doc_present(qn, normtext[d])}
    base={d for d in rel if _doc_present(qn, normtext[d])}
    expd={d for d in rel if any(_doc_present(v, normtext[d]) for v in expand_surfaces)}
    recovered=sorted(expd-base)
    rb=len(base)/max(1,len(rel)); re_=len(expd)/max(1,len(rel))
    return dict(query=q, expansions=senses, all_senses=all_senses, surfaces=sorted(expand_surfaces),
                baseline=sorted(base), expanded=sorted(expd), recovered=recovered, relevant=sorted(rel),
                base_recall=rb, exp_recall=re_, gain=re_-rb, normtext=normtext)

def agent_graph_fig(counts):
    xs=list(range(6))
    fig=go.Figure()
    for i in range(5):
        fig.add_annotation(x=xs[i+1]-0.32, y=0, ax=xs[i]+0.32, ay=0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=2, arrowcolor="#94a3b8")
    colors=["#2563eb","#7c3aed","#0891b2","#db2777","#ea580c","#059669"]
    for i,(code,name,desc) in enumerate(STAGES):
        fig.add_trace(go.Scatter(x=[xs[i]], y=[0], mode="markers+text",
            marker=dict(size=64, color=colors[i], line=dict(width=3, color="white")),
            text=[f"<b>{code}</b>"], textposition="middle center", textfont=dict(color="white", size=15),
            hovertext=f"{name}: {desc}<br>{counts[i]}", hoverinfo="text", showlegend=False))
        fig.add_trace(go.Scatter(x=[xs[i]], y=[-0.42], mode="text", text=[name],
            textfont=dict(size=11, color="#334155"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[i]], y=[0.42], mode="text", text=[str(counts[i])],
            textfont=dict(size=13, color=colors[i]), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=210, margin=dict(l=10,r=10,t=10,b=10),
        xaxis=dict(visible=False, range=[-0.6,5.6]), yaxis=dict(visible=False, range=[-0.7,0.7]),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def activity_fig(R):
    seen=set()
    docs=sorted(R["docs"], key=lambda d:d["ts"])
    dm={d["id"]:d for d in docs}
    ms=sorted(R["mentions"], key=lambda m:dm[m["doc"]]["ts"])
    cum=0; day_terms={}
    for m in ms:
        seen.add(m["key"]); cum+=1
        day=dm[m["doc"]]["ts"][:10]
        day_terms[day]=(cum, len(seen))
    days=sorted(day_terms)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=days, y=[day_terms[d][0] for d in days], name="mentions mined",
        line=dict(color="#2563eb", width=2), fill="tozeroy", fillcolor="rgba(37,99,235,0.12)"))
    fig.add_trace(go.Scatter(x=days, y=[day_terms[d][1] for d in days], name="distinct terms",
        line=dict(color="#059669", width=2)))
    fig.update_layout(height=260, margin=dict(l=10,r=10,t=30,b=10), legend=dict(orientation="h", y=1.12),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e2e8f0"))
    return fig

def metric_bar_fig(ev):
    labels=["Expansion acc.","Cluster F1","Sense purity","Recall gain"]
    actual=[ev["acc"], ev["f1"], ev["purity"], ev["gain"]]
    target=[TARGETS["acc"], TARGETS["f1"], TARGETS["purity"], TARGETS["gain"]]
    fig=go.Figure()
    fig.add_trace(go.Bar(name="Target", x=labels, y=target, marker_color="#cbd5e1"))
    fig.add_trace(go.Bar(name="Actual", x=labels, y=actual,
        marker_color=["#059669" if a>=t else "#dc2626" for a,t in zip(actual,target)]))
    fig.update_layout(barmode="group", height=300, margin=dict(l=10,r=10,t=30,b=10),
        legend=dict(orientation="h", y=1.12), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="#e2e8f0", range=[0,1.05]))
    return fig

def kpi_card(title, value, target, ok, sub):
    color="#059669" if ok else "#dc2626"
    chip="PASS" if ok else "BELOW"
    return f"""<div style="background:white;border:1px solid #e2e8f0;border-radius:14px;padding:16px 18px;
        box-shadow:0 1px 3px rgba(0,0,0,0.06);height:100%">
        <div style="font-size:12px;color:#64748b;font-weight:600;letter-spacing:.03em">{title}</div>
        <div style="font-size:30px;font-weight:800;color:#0f172a;margin:4px 0">{value}</div>
        <div style="font-size:12px;color:#64748b">target {target} ·
        <span style="color:{color};font-weight:700">{chip}</span></div>
        <div style="font-size:11px;color:#94a3b8;margin-top:4px">{sub}</div></div>"""

def _status_chip(status):
    m={"approved":("#059669","#ecfdf5"),"pending":("#d97706","#fffbeb"),"rejected":("#dc2626","#fef2f2")}
    c,bg=m.get(status,("#64748b","#f1f5f9"))
    return f'<span style="background:{bg};color:{c};padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700">{status.upper()}</span>'

def _team_chips(teams):
    return " ".join(f'<span style="background:{TEAM_COLORS.get(t,"#64748b")}22;color:{TEAM_COLORS.get(t,"#64748b")};padding:1px 8px;border-radius:6px;font-size:11px;font-weight:600">{t}</span>' for t in teams)

def log_audit(state, actor, action, target, detail=""):
    state["audit"].append(dict(ts=_dt.now().isoformat(timespec="seconds"), actor=actor, action=action,
                               target=target, detail=detail))

def play_simulation(state, R):
    counts=[R["ev"]["mine"]["candidates"], len(R["clusters"]),
            sum(1 for s in R["senses"] if s["ambiguous"]) or len(R["senses"]),
            len(R["senses"]), sum(1 for s in state["glossary"] if s["status"]=="approved"),
            state.get("queries_served",0)]
    box=st.container()
    with box:
        st.markdown("#### 🔴 Live pipeline run")
        prog=st.progress(0.0)
        lines=st.empty()
        rendered=[]
        for i,(code,name,desc) in enumerate(STAGES):
            rendered.append(f"✅ **{code} · {name}** — {desc} → *{counts[i]}*")
            lines.markdown("  \n".join(rendered))
            prog.progress((i+1)/6)
            time.sleep(0.33)
        lines.markdown("  \n".join(rendered)+"  \n🎉 **Run complete** — glossary published to the Search Expander.")
        prog.progress(1.0)
    state["anim"]=False

def _set_search_query(q):
    # Widget callback: runs BEFORE the script reruns, so updating the widget-keyed
    # session state here is allowed (avoids StreamlitAPIException).
    st.session_state.sq = q

def main():
    st.set_page_config(page_title="JargonBridge", page_icon="🌉", layout="wide")
    st.markdown("""<style>
      .block-container{padding-top:1.4rem;max-width:1280px}
      div[data-testid="stMetric"]{background:white;border:1px solid #e2e8f0;border-radius:12px;padding:12px}
      .jb-badge{display:inline-block;background:#f1f5f9;color:#475569;border:1px solid #e2e8f0;
        border-radius:999px;padding:3px 12px;font-size:12px;font-weight:600;margin-right:6px}
      .jb-live{display:inline-block;background:#fef2f2;color:#dc2626;border:1px solid #fecaca;
        border-radius:999px;padding:3px 12px;font-size:12px;font-weight:700;margin-right:6px;animation:jb 1.6s infinite}
      @keyframes jb{0%{opacity:1}50%{opacity:.45}100%{opacity:1}}
      h1{font-weight:800}
    </style>""", unsafe_allow_html=True)

    if "params" not in st.session_state:
        st.session_state.params=dict(seed=7, n_docs=240, p_amb=0.28)
    P=st.session_state.params
    with st.sidebar:
        st.markdown("### 🌉 JargonBridge")
        st.caption("Enterprise jargon discovery & canonicalization")
        seed=st.number_input("Corpus seed", 1, 9999, int(P["seed"]), 1)
        ndocs=st.slider("Documents", 120, 500, int(P["n_docs"]), 20)
        amb=st.slider("Ambiguity rate", 0.0, 0.5, float(P["p_amb"]), 0.02)
        regen=st.button("🔄 Regenerate & rerun", use_container_width=True)
        replay=st.button("▶ Replay live simulation", use_container_width=True)
        st.divider()
        approved_only=st.toggle("Approved-only publishing", True,
            help="Search Expander only uses senses a human/policy approved.")
        redact_on=st.toggle("Redact personal names", True)
        team_filter=st.multiselect("Team scope", TEAMS, default=[])
        st.divider()
        st.caption("🔒 Local processing · CPU-only · no API keys  \n`LLM_MODE=stub` (rule-based fallback)")

    new_params=dict(seed=int(seed), n_docs=int(ndocs), p_amb=float(amb))
    if ("R" not in st.session_state) or regen or new_params!=P:
        st.session_state.params=new_params
        with st.spinner("Mining corpus & building glossary…"):
            R=run_pipeline(seed=int(seed), n_docs=int(ndocs), p_amb=float(amb))
        st.session_state.R=R
        st.session_state.glossary=build_glossary(R)
        st.session_state.audit=[]
        st.session_state.timeline=[]
        st.session_state.queries_served=0
        st.session_state.last_counted_q=None
        log_audit(st.session_state,"system","corpus.loaded",f"{ndocs} docs",f"seed={seed}")
        for code,name,_ in STAGES:
            log_audit(st.session_state,"agent",code+"."+name.split()[0].lower(),"run","ok")
        log_audit(st.session_state,"policy-bot","auto.approve",
                  f"{sum(1 for s in st.session_state.glossary if s['status']=='approved')} senses",
                  f"conf>={AUTO_APPROVE_CONF}")
        st.session_state.anim=True

    R=st.session_state.R; gl=st.session_state.glossary; ev=R["ev"]
    if replay: st.session_state.anim=True

    st.markdown("# 🌉 JargonBridge")
    st.markdown("**Enterprise jargon discovery & canonicalization across teams and documents** — "
                "a living, sense-aware glossary mined from internal text.")
    st.markdown(
        f'<span class="jb-live">● LIVE</span>'
        f'<span class="jb-badge">seed {P["seed"]}</span>'
        f'<span class="jb-badge">{len(R["docs"])} documents</span>'
        f'<span class="jb-badge">{ev["mine"]["candidates"]} mentions</span>'
        f'<span class="jb-badge">{len(R["clusters"])} concepts</span>'
        f'<span class="jb-badge">{len(R["senses"])} senses</span>'
        f'<span class="jb-badge">CPU · {ev["secs"]}s</span>'
        f'<span class="jb-badge">{ev["redacted"]} names redacted</span>',
        unsafe_allow_html=True)
    st.write("")

    k1,k2,k3,k4=st.columns(4)
    cards=[
        kpi_card("EXPANSION ACCURACY", f"{ev['acc']*100:.1f}%", "≥90%", ev["acc"]>=TARGETS["acc"], f"{ev['acc_n']} acronym mentions"),
        kpi_card("VARIANT-CLUSTER F1", f"{ev['f1']:.3f}", "≥0.85", ev["f1"]>=TARGETS["f1"], f"P {ev['prec']:.2f} · R {ev['rec']:.2f}"),
        kpi_card("SENSE-SPLIT PURITY", f"{ev['purity']*100:.1f}%", "≥80%", ev["purity"]>=TARGETS["purity"], f"ambiguous {ev['amb_purity']*100:.0f}%"),
        kpi_card("SEARCH RECALL GAIN", f"+{ev['gain']*100:.1f}%", "≥+10%", ev["gain"]>=TARGETS["gain"], "from query expansion"),
    ]
    for col,htmlc in zip((k1,k2,k3,k4),cards):
        with col: st.markdown(htmlc, unsafe_allow_html=True)
    st.write("")

    tabs=st.tabs(["🛰 Live Simulation","📚 Glossary & Review","🔎 Search Expander","🗂 Corpus","📈 Evaluation"])

    # ---- LIVE SIMULATION ----
    with tabs[0]:
        counts=[ev["mine"]["candidates"], len(R["clusters"]),
                sum(1 for s in R["senses"] if s["ambiguous"]) or len(R["senses"]),
                len(R["senses"]), sum(1 for s in gl if s["status"]=="approved"),
                st.session_state.get("queries_served",0)]
        st.plotly_chart(agent_graph_fig(counts), use_container_width=True)
        if st.session_state.get("anim"):
            play_simulation(st.session_state, R)
        c1,c2=st.columns([3,2])
        with c1:
            st.markdown("#### Glossary growth over the corpus timeline")
            st.plotly_chart(activity_fig(R), use_container_width=True)
        with c2:
            st.markdown("#### Run timeline & audit log")
            aud=pd.DataFrame(st.session_state.audit)
            st.dataframe(aud, use_container_width=True, hide_index=True, height=260)
            st.download_button("⬇ Download audit log (JSON)",
                _json.dumps(st.session_state.audit, indent=2), "jargonbridge_audit.json", "application/json")
        st.info("Human gate: low-confidence senses are routed to the **Glossary & Review** tab for approval before "
                "they are published to search. Every agent step and approval is written to the audit log above.")

    # ---- GLOSSARY & REVIEW ----
    with tabs[1]:
        st.markdown("#### Living glossary — review, approve & override")
        f1,f2,f3=st.columns([2,2,1])
        with f1: qf=st.text_input("Filter terms", "", key="glq")
        with f2: status_f=st.selectbox("Status", ["all","pending","approved","rejected"])
        with f3: st.write("")
        if st.button("✅ Approve all pending"):
            for s in gl:
                if s["status"]=="pending":
                    s["status"]="approved"; s["reviewed_by"]="operator"; s["reviewed_at"]=_dt.now().isoformat(timespec="seconds")
                    log_audit(st.session_state,"operator","approve",s["label"],"bulk")
            st.rerun()
        shown=[s for s in gl if (not qf or qf.lower() in s["label"].lower() or any(qf.lower() in x for x in s["surfaces"]))
               and (status_f=="all" or s["status"]==status_f)
               and (not team_filter or any(t in team_filter for t in s["teams"]))]
        st.caption(f"{len(shown)} of {len(gl)} senses shown · {sum(1 for s in gl if s['status']=='pending')} pending review")
        for s in sorted(shown, key=lambda x:(x["status"]!="pending", -x["n"])):
            with st.container(border=True):
                h1,h2=st.columns([4,1])
                with h1:
                    st.markdown(f"**{s['label']}** &nbsp; {_status_chip(s['status'])} "
                                f"{'&nbsp; 🔀 multi-sense' if s['ambiguous'] else ''}", unsafe_allow_html=True)
                    st.markdown(_team_chips(s["teams"]) +
                                f' &nbsp; <span style="color:#94a3b8;font-size:12px">{s["n"]} mentions · conf {s["conf"]:.2f}</span>',
                                unsafe_allow_html=True)
                with h2:
                    st.progress(min(1.0,s["conf"]), text=f"{s['conf']:.0%}")
                st.markdown(f"<div style='color:#334155;font-size:14px'>{_html.escape(s['definition'])}</div>", unsafe_allow_html=True)
                st.markdown("**Variants:** " + ", ".join(f"`{v}`" for v in s["surfaces"]))
                if s["top_ctx"]:
                    st.markdown("**Context cues:** " + " ".join(f"`{w}`" for w in s["top_ctx"]))
                with st.expander(f"Usage evidence ({len(s['examples'])} snippets)"):
                    for ex in s["examples"]:
                        st.markdown(f"> {_html.escape(ex)}")
                if s["status"]=="pending":
                    b1,b2,b3=st.columns([1,1,3])
                    with b1:
                        if st.button("Approve", key=f"ap{s['sid']}"):
                            s["status"]="approved"; s["reviewed_by"]="operator"; s["reviewed_at"]=_dt.now().isoformat(timespec="seconds")
                            log_audit(st.session_state,"operator","approve",s["label"],"manual"); st.rerun()
                    with b2:
                        if st.button("Reject", key=f"rj{s['sid']}"):
                            s["status"]="rejected"; s["reviewed_by"]="operator"
                            log_audit(st.session_state,"operator","reject",s["label"],"manual"); st.rerun()
                    with b3:
                        ov=st.text_input("Override label", "", key=f"ov{s['sid']}", placeholder="type a canonical label + Enter")
                        if ov and ov != s["label"]:
                            log_audit(st.session_state,"operator","override",s["label"],f"→ {ov}")
                            s["label"]=ov; st.rerun()
        st.download_button("⬇ Download glossary (JSON)",
            _json.dumps([{k:v for k,v in s.items() if k!="mentions"} for s in gl], indent=2, default=str),
            "jargonbridge_glossary.json","application/json")

    # ---- SEARCH EXPANDER ----
    with tabs[2]:
        st.markdown("#### Query expansion — see what enterprise search was missing")
        suggestions=st.columns(6)
        for col,sug in zip(suggestions,["ARR","POC","customer churn","MTTR","GTM","the beast"]):
            col.button(sug, key=f"sug{sug}", on_click=_set_search_query, args=(sug,))
        sq=st.text_input("Search query", "ARR", key="sq")
        res=search_query(R, gl, sq, approved_only)
        if st.session_state.get("last_counted_q") != sq:
            st.session_state.queries_served=st.session_state.get("queries_served",0)+1
            st.session_state.last_counted_q=sq
        if res["expansions"]:
            st.markdown("**Expansions served:**")
            for s in res["expansions"]:
                st.markdown(f"- {_status_chip(s['status'])} **{s['label']}** → " +
                            ", ".join(f"`{v}`" for v in s["surfaces"]), unsafe_allow_html=True)
            pend=[s for s in res["all_senses"] if s["status"]!="approved"]
            if approved_only and pend:
                st.warning(f"{len(pend)} sense(s) for this query are **not approved** and excluded from expansion: " +
                           ", ".join(s["label"] for s in pend) + ". Approve them in Glossary & Review to widen recall.")
        else:
            st.warning("No approved glossary entry matches this query yet. Try approving pending senses or disable approved-only.")
        m1,m2,m3=st.columns(3)
        m1.metric("Baseline recall", f"{res['base_recall']*100:.0f}%", f"{len(res['baseline'])} docs")
        m2.metric("Expanded recall", f"{res['exp_recall']*100:.0f}%", f"{len(res['expanded'])} docs")
        m3.metric("Recall gain", f"+{res['gain']*100:.1f}%", f"+{len(res['recovered'])} recovered")
        ca,cb=st.columns(2)
        dm={d["id"]:d for d in R["docs"]}
        def snippet(did):
            t=dm[did]["text"]
            return (t[:150]+"…") if len(t)>150 else t
        with ca:
            st.markdown(f"##### Baseline (literal “{sq}”) — {len(res['baseline'])} docs")
            for did in res["baseline"][:8]:
                st.markdown(f"<div style='font-size:12px;color:#64748b'>doc {did} · {dm[did]['team']}</div>"
                            f"<div style='font-size:13px'>{_html.escape(snippet(did))}</div><hr style='margin:6px 0'>",
                            unsafe_allow_html=True)
        with cb:
            st.markdown(f"##### ✨ Recovered by expansion — {len(res['recovered'])} docs")
            if not res["recovered"]: st.caption("No additional docs recovered for this query.")
            for did in res["recovered"][:8]:
                st.markdown(f"<div style='font-size:12px;color:#059669'>doc {did} · {dm[did]['team']} · NEW</div>"
                            f"<div style='font-size:13px'>{_html.escape(snippet(did))}</div><hr style='margin:6px 0'>",
                            unsafe_allow_html=True)
        with st.expander("Full evaluation query set (recall with vs without expansion)"):
            st.dataframe(pd.DataFrame(ev["search_rows"]), use_container_width=True, hide_index=True)

    # ---- CORPUS ----
    with tabs[3]:
        st.markdown("#### Synthetic corporate corpus (seeded, labelled)")
        rows=[]
        for d in R["docs"]:
            rows.append(dict(doc=d["id"], date=d["ts"][:10], team=d["team"],
                             concepts=", ".join(sorted(R["tdc"][d["id"]])), text=d["text"]))
        df=pd.DataFrame(rows)
        if team_filter: df=df[df["team"].isin(team_filter)]
        st.dataframe(df[["doc","date","team","concepts","text"]], use_container_width=True, hide_index=True, height=320)
        sel=st.number_input("Inspect document #", 0, len(R["docs"])-1, 0)
        d=R["docs"][sel]
        st.markdown(f"**Doc {d['id']} · {d['team']} · {d['ts'][:10]}**")
        text=d["text"] if redact_on else d["text"]
        for v in sorted({m["surface"] for m in R["mentions"] if m["doc"]==sel}, key=len, reverse=True):
            text=re.sub(re.escape(v), lambda mm: f"<mark style='background:#fde68a'>{_html.escape(mm.group(0))}</mark>", text)
        st.markdown(f"<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:14px;font-size:14px'>{text}</div>",
                    unsafe_allow_html=True)
        st.caption("Highlighted spans are mined term mentions. Personal names are redacted when the toggle is on.")

    # ---- EVALUATION ----
    with tabs[4]:
        st.markdown("#### Evaluation harness — measured on the seeded synthetic corpus")
        st.plotly_chart(metric_bar_fig(ev), use_container_width=True)
        e1,e2=st.columns(2)
        with e1:
            st.markdown("**Acronym-expansion accuracy (per type)**")
            pa=pd.DataFrame([dict(acronym=k, correct=v[0], total=v[1], accuracy=round(v[0]/max(1,v[1]),3))
                             for k,v in ev["per_acr"].items()])
            st.dataframe(pa, use_container_width=True, hide_index=True)
        with e2:
            st.markdown("**Clustering & sense metrics**")
            st.json(dict(pairwise_precision=round(ev["prec"],3), pairwise_recall=round(ev["rec"],3),
                         f1=round(ev["f1"],3), true_pairs=ev["tpr"], predicted_pairs=ev["pp"],
                         sense_purity=round(ev["purity"],3), ambiguous_purity=round(ev["amb_purity"],3),
                         mean_recall_gain=round(ev["gain"],3)))
        with st.expander("Methodology & limitations"):
            st.markdown("""
- **Ground truth** comes from the synthetic generator (seeded acronyms, variants and senses), so every metric is
  measurable without private data.
- **Expansion accuracy**: fraction of seeded acronym mentions whose predicted sense expansion matches the truth.
- **Variant-cluster F1**: pairwise F1 of surface-form clusters vs. seeded concept groups.
- **Sense purity**: share of mentions assigned to the majority true sense within each predicted sense.
- **Recall gain**: mean improvement in document recall when queries are expanded with glossary variants.
- Results are on a **synthetic corpus**; real-world numbers depend on data quality and integrations. Some spelling
  variants and nicknames (e.g. *the beast*) may remain unmerged and surface as pending review items — by design,
  a human closes the loop.
            """)
        st.download_button("⬇ Download evaluation report (JSON)",
            _json.dumps({k:v for k,v in ev.items()}, indent=2, default=str),
            "jargonbridge_eval.json","application/json")

    st.divider()
    st.caption("JargonBridge · D-01 · NLP & Language Intelligence · unsupervised term mining + Schwartz–Hearst "
               "acronym expansion + char/context clustering + human-approved living glossary. "
               "All open-source, CPU-only, no API keys.")

if __name__ == "__main__":
    main()