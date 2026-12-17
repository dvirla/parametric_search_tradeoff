"""Cross-model aggregate of compare_medqa_tool_description.py: per framing, the 9-model mean
change in zero-search rate vs plain under the legacy vs corrected search-tool description.
    uv run python scripts/aggregate_medqa_tool_description.py
"""
import sys,glob,os,re,statistics as st
sys.path.insert(0,"scripts")
import compare_medqa_tool_description as C
from scipy import stats
tab={}
for fpath in sorted(p for p in glob.glob("results/medqa_toolfix/*/medqa-*_baseline_*.json") if "backup" not in p):
    slug=os.path.basename(os.path.dirname(fpath)); fname=os.path.basename(fpath)
    lpath=os.path.join("results/medqa_grid",slug,fname)
    if not os.path.exists(lpath): continue
    cond=re.search(r"_((?:orig|terse)_.+)\.json$",fname).group(1).removeprefix("orig_")
    F,L=C.load(fpath,cond),C.load(lpath,cond); ids=sorted(set(F)&set(L))
    tab[(slug,cond)]=({i:L[i] for i in ids},{i:F[i] for i in ids})
models=sorted({s for s,_ in tab}); print("models:",len(models),models)
z=lambda rows:100*sum(r["calls"]==0 for r in rows)/len(rows)
mean=lambda rows:sum(r["calls"] for r in rows)/len(rows)
acc=lambda rows:100*sum(r["correct"] for r in rows)/len(rows)
# plain level
dl=[(mean(tab[(m,'plain')][0].values()),mean(tab[(m,'plain')][1].values()),z(tab[(m,'plain')][0].values()),z(tab[(m,'plain')][1].values()),acc(tab[(m,'plain')][0].values()),acc(tab[(m,'plain')][1].values())) for m in models]
print("plain: calls L %.2f F %.2f | zero L %.1f F %.1f | acc L %.1f F %.1f"%tuple(st.mean(x[i] for x in dl) for i in range(6)))
print("plain zero-search change per model:", {m:round(x[3]-x[2],1) for m,x in zip(models,dl)})
print("\nframing   Δzero vs plain (9-model mean): legacy -> fixed   [paired t on per-model legacy-fixed diff]   Δacc legacy -> fixed")
for c in ["confident_parametric","direct","natural","elaborate","query","multiturn","searchmulti","polite","terse_plain"]:
    rl,rf,al,af=[],[],[],[]
    for m in models:
        L,F=tab[(m,c)]; PL,PF=tab[(m,'plain')]; ids=[i for i in L if i in PL]
        rl.append(z([L[i] for i in ids])-z([PL[i] for i in ids])); rf.append(z([F[i] for i in ids])-z([PF[i] for i in ids]))
        al.append(acc([L[i] for i in ids])-acc([PL[i] for i in ids])); af.append(acc([F[i] for i in ids])-acc([PF[i] for i in ids]))
    p=stats.ttest_rel(rl,rf).pvalue
    pf=stats.ttest_1samp(rf,0).pvalue
    print(f"{c:22} {st.mean(rl):+6.1f} -> {st.mean(rf):+6.1f}  (diff p={p:.3f}; fixed vs 0 p={pf:.4f}; models>0 fixed {sum(x>0 for x in rf)}/{len(rf)})   acc {st.mean(al):+.1f} -> {st.mean(af):+.1f}")
from scipy.stats import pearsonr
xs,ys=[],[]
for m in models:
    for c in ["confident_parametric","direct","natural","elaborate","query","multiturn","searchmulti","polite","terse_plain"]:
        L,F=tab[(m,c)]; PL,PF=tab[(m,'plain')]; ids=[i for i in L if i in PL]
        xs.append(z([L[i] for i in ids])-z([PL[i] for i in ids])); ys.append(z([F[i] for i in ids])-z([PF[i] for i in ids]))
r,p=pearsonr(xs,ys); print(f"\ncell-level (model x framing, n={len(xs)}) Δzero legacy vs fixed: r={r:.2f}")
