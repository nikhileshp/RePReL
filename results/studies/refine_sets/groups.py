import json,sys; sys.path.insert(0,"results/studies/refine_sets")
from sets import I,R,OWN
from statistics import mean
AG={"at(agent)","facing"}
def sets(o):
    i,r=set(I[o].split()),set(R[o].split()); return {"I":i,"I+agent":i|AG,"R":r,"I|R":i|r,"all":None}
tot={k:[0,0,0,[]] for k in("I","I+agent","R","I|R","all")}
fin={}
for o in I:
    d,op=o.split("/"); v="through" if d=="taxi" else "around"; B=f"results/studies/main/{v}"
    val=json.load(open(f"{B}/validation/{d}.json")); lo=json.load(open(f"{B}/loops/{d}.json")); rd=json.load(open(f"results/studies/refine_sets/reads/{d}_{op}.json"))
    line=[]
    for n,S in sets(o).items():
        av=[];c=u=0
        for run in range(5):
            ks=[k for k,x in rd.items() if k.split("|")[1]==str(run) and (S is None or (set(x["phi"])|set(x["psi"]))-OWN<=S)]
            c+=len(ks);u+=sum(val[k]["done"]>=.98 for k in ks)
            ks=[k for k in ks if lo[k]["starts"]==0]
            b=min(ks,key=lambda k:(-round(val[k]["done"],2),lo[k]["states"],k.split("|")[3])) if ks else None
            av.append(b)
        sc=mean(val[b]["done"] if b else 0 for b in av)
        t=tot[n];t[0]+=c;t[1]+=u;t[2]+=sum(b is not None for b in av);t[3].append(sc)
        line.append(f"{n} {u}/{c} p{sum(b is not None for b in av)} {sc:.2f}")
        fin[o,n]=av
    same=[sum(a==b and a is not None for a,b in zip(fin[o,n],fin[o,"all"])) for n in("I","I+agent","R","I|R")]
    print(f"{o:24s}"," | ".join(line)," same pick as main:",same)
for n,t in tot.items(): print(n,t[0],t[1],round(t[1]/max(t[0],1),2),"runs with pick",t[2],"/80 mean",round(mean(t[3]),2))
print("---- by predicate name")
import re
nm=lambda S:{re.sub(r"\(.*","",x) for x in S}
def norm(S):
    S=set(S); out=nm(S)
    if "hp" in out: out.add("dead")
    if "with" in out: pass
    return out
for lab in("R names","I names","I|R names"):
    T=[0,0,0,[]]
    print("##",lab)
    for o in I:
        d,op=o.split("/"); v="through" if d=="taxi" else "around"; B=f"results/studies/main/{v}"
        val=json.load(open(f"{B}/validation/{d}.json")); lo=json.load(open(f"{B}/loops/{d}.json")); rd=json.load(open(f"results/studies/refine_sets/reads/{d}_{op}.json"))
        i,r=set(I[o].split()),set(R[o].split()); S=norm({"R names":r,"I names":i,"I|R names":i|r}[lab])
        av=[];c=u=0;miss=set()
        for run in range(5):
            ks=[k for k in rd if k.split("|")[1]==str(run)]
            for k in ks:
                miss|=nm((set(rd[k]["phi"])|set(rd[k]["psi"]))-OWN)-S if val[k]["done"]>=.98 else set()
            ks=[k for k in ks if nm((set(rd[k]["phi"])|set(rd[k]["psi"]))-OWN)<=S]
            c+=len(ks);u+=sum(val[k]["done"]>=.98 for k in ks)
            ks=[k for k in ks if lo[k]["starts"]==0]
            av.append(min(ks,key=lambda k:(-round(val[k]["done"],2),lo[k]["states"],k.split("|")[3])) if ks else None)
        sc=mean(val[b]["done"] if b else 0 for b in av); T[0]+=c;T[1]+=u;T[2]+=sum(b is not None for b in av);T[3].append(sc)
        print(f"{o:24s} {u}/{c} p{sum(b is not None for b in av)} {sc:.2f} read but not shown: {miss}")
    print(lab,T[:3],round(mean(T[3]),2))
