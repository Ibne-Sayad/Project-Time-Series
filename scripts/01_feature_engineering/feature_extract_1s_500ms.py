# === step2_features_pca_tsne_longwin.py ===
# Same pipeline as step2_features_pca_tsne.py
# but using 1-second windows (1000 ms) with 500 ms step.
# Generates subject-level aggregated features and PCA/t-SNE visualizations.

import os, re, glob, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Optional tsfresh
_HAVE_TSFRESH = True
try:
    from tsfresh.feature_extraction import extract_features
except Exception:
    _HAVE_TSFRESH = False

warnings.filterwarnings("ignore", category=UserWarning)
RESULTS = Path("results_longwin"); RESULTS.mkdir(exist_ok=True)

# ---------- Helper functions ----------
FNAME_RE = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})_(\d{2})\.txt$", re.IGNORECASE)
SUBJ_RE  = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})$", re.IGNORECASE)

def read_demographics():
    demo_path = Path("data/demographics.xls")
    df = pd.read_excel(demo_path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "ID":"id","Study":"study","Group":"group",
        "Subjnum":"subjnum","Gender":"sex",
        "Age":"age","Weight (kg)":"weight_kg"
    })
    df["sex"] = df["sex"].astype(str).str.lower().replace({"m":"male","f":"female"})
    df["subjnum"] = df["subjnum"].astype(str).str.extract(r"(\d+)", expand=False).fillna("0").astype(int).map(lambda x: f"{x:02d}")
    df["study"] = df["study"].astype(str).str[:2].str.title()
    df["label"] = df["group"].astype(str).str.lower().map(
        lambda g: "patient" if "pt" in g or "parkinson" in g else "control"
    )
    df["subject_id"] = df["study"] + df["group"].str[:2].str.title() + df["subjnum"]
    return df[["subject_id","label","sex","age","weight_kg"]].drop_duplicates()

def parse_signal_txt(path):
    name = Path(path).name
    m = FNAME_RE.match(name)
    if not m: return pd.DataFrame()
    study, group_tok, subjnum, walk = m.groups()
    subject_id = f"{study.title()}{group_tok.title()}{subjnum}"
    label = "control" if group_tok.lower()=="co" else "patient"
    raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python", comment="#")
    if raw.shape[1] < 19: return pd.DataFrame()
    t = pd.to_numeric(raw.iloc[:,0], errors="coerce")
    left  = pd.to_numeric(raw.iloc[:,17], errors="coerce")
    right = pd.to_numeric(raw.iloc[:,18], errors="coerce")
    ldf = pd.DataFrame({"subject_id":subject_id,"time":t,"foot":"left","value":left,"label":label})
    rdf = pd.DataFrame({"subject_id":subject_id,"time":t,"foot":"right","value":right,"label":label})
    return pd.concat([ldf,rdf], ignore_index=True).dropna(subset=["time","value"])

def load_all_signals():
    files = sorted(set(glob.glob("data/*.txt") + glob.glob("data/**/*.txt", recursive=True)))
    dfs=[]
    for f in files:
        try:
            d=parse_signal_txt(f)
            if not d.empty: dfs.append(d)
        except Exception as e: print(f"skip {f}: {e}")
    return pd.concat(dfs, ignore_index=True)

def resample_uniform(t, y, fs):
    t,y=np.asarray(t,float),np.asarray(y,float)
    mask=np.isfinite(t)&np.isfinite(y)
    t,y=t[mask],y[mask]
    if t.size<2: return np.array([]),np.array([])
    t=t-t.min(); grid=np.arange(0,t.max(),1/fs)
    return grid,np.interp(grid,t,y)

def make_windows(y, win_len, step_len):
    n=len(y)
    if n<win_len: return np.empty((0,win_len))
    starts=np.arange(0,n-win_len+1,step_len)
    return np.vstack([y[s:s+win_len] for s in starts])

def compute_window_features_numpy(wmat):
    mean=wmat.mean(1)
    std=wmat.std(1,ddof=1)
    xc=wmat-mean[:,None]
    m2=(xc**2).mean(1); m3=(xc**3).mean(1); m4=(xc**4).mean(1)
    skew=m3/np.where(m2<=0,np.nan,m2**1.5)
    kurt=m4/np.where(m2<=0,np.nan,m2**2)-3
    return pd.DataFrame({"mean":mean,"standard_deviation":std,"skewness":skew,"kurtosis":kurt})

def compute_window_features_tsfresh(long_df):
    fc={"value":{"mean":None,"standard_deviation":None,"skewness":None,"kurtosis":None}}
    feats=extract_features(long_df,column_id="win_id",column_sort="t",kind_to_fc_parameters=fc,n_jobs=os.cpu_count()-1)
    feats=feats.rename(columns={
        "value__mean":"mean",
        "value__standard_deviation":"standard_deviation",
        "value__skewness":"skewness",
        "value__kurtosis":"kurtosis"
    })
    feats.reset_index(inplace=True)
    feats.rename(columns={"index":"win_id"},inplace=True)
    return feats

# ---------- Embeddings ----------
def plot_embeddings(X, y, prefix):
    scaler=StandardScaler(); Xz=scaler.fit_transform(X)
    # PCA
    Zp=PCA(n_components=2,random_state=42).fit_transform(Xz)
    plt.figure(figsize=(7,6))
    for lab,mk in [("control","o"),("patient","^")]:
        m=(y==lab).values
        plt.scatter(Zp[m,0],Zp[m,1],label=lab,marker=mk,s=40,alpha=0.8)
    plt.title("PCA (z-scored features)"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS/f"{prefix}_pca.png",dpi=200); plt.close()

    if len(X)>5:
        perp=max(5,min(30,len(X)-1))
        Zt=TSNE(n_components=2,learning_rate='auto',perplexity=perp,init="pca",random_state=42).fit_transform(Xz)
        plt.figure(figsize=(7,6))
        for lab,mk in [("control","o"),("patient","^")]:
            m=(y==lab).values
            plt.scatter(Zt[m,0],Zt[m,1],label=lab,marker=mk,s=40,alpha=0.8)
        plt.title(f"t-SNE (perp={perp})"); plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS/f"{prefix}_tsne.png",dpi=200); plt.close()

# ---------- Main ----------
def main():
    fs=100.0           # Hz
    window_ms=1000.0   # 1 sec
    step_ms=500.0      # 0.5 sec
    win_len=int(round(fs*window_ms/1000.0))
    step_len=int(round(fs*step_ms/1000.0))

    print(f"== Using window {window_ms} ms and step {step_ms} ms ==")
    meta=read_demographics()
    signals=load_all_signals()
    subj_map=meta.set_index("subject_id")["label"].to_dict()

    win_records=[]; win_meta=[]; win_feats_all=[]
    for (sid,foot),sub in signals.groupby(["subject_id","foot"]):
        sub=sub.sort_values("time")
        t,y=sub["time"].to_numpy(),sub["value"].to_numpy()
        t,y=resample_uniform(t,y,fs)
        if len(t)<win_len: continue
        wmat=make_windows(y,win_len,step_len)
        if _HAVE_TSFRESH:
            times=np.arange(win_len)/fs
            for i in range(wmat.shape[0]):
                wid=f"{sid}__{foot}__{i:06d}"
                df=pd.DataFrame({"win_id":wid,"t":times,"value":wmat[i]})
                win_records.append(df); win_meta.append((wid,sid,foot,subj_map.get(sid,"unknown")))
        else:
            feats=compute_window_features_numpy(wmat)
            feats["win_id"]=[f"{sid}__{foot}__{i:06d}" for i in range(len(feats))]
            feats["subject_id"]=sid; feats["foot"]=foot; feats["label"]=subj_map.get(sid,"unknown")
            win_feats_all.append(feats)

    if _HAVE_TSFRESH:
        long_df=pd.concat(win_records,ignore_index=True)
        feats=compute_window_features_tsfresh(long_df)
        meta_df=pd.DataFrame(win_meta,columns=["win_id","subject_id","foot","label"])
        feats=meta_df.merge(feats,on="win_id",how="left")
    else:
        feats=pd.concat(win_feats_all,ignore_index=True)

    feats.to_csv(RESULTS/"features_windows_1s_500ms.csv", index=False)
    print(f"✅ Window-level features saved: results_longwin/features_windows_1s_500ms.csv  (rows={len(feats):,})")

    # Aggregate
    numeric=["mean","standard_deviation","skewness","kurtosis"]
    agg1=feats.groupby(["subject_id","foot"])[numeric].agg(["mean","std",pd.Series.skew,pd.Series.kurt]).reset_index()
    agg1.columns=["subject_id","foot"]+[f"{a}_{b}" for (a,b) in agg1.columns[2:]]
    agg2=agg1.groupby("subject_id",as_index=False).mean(numeric_only=True)
    agg2["label"]=agg2["subject_id"].map(subj_map)
    agg2.to_csv(RESULTS/"features_subject_agg_1s_500ms.csv", index=False)
    print(f"✅ Subject-level features saved: results_longwin/features_subject_agg_1s_500ms.csv  (rows={len(agg2):,})")

    X=agg2.drop(columns=["subject_id","label"]); y=agg2["label"].fillna("unknown")
    plot_embeddings(X,y,"subject")
    print("✅ PCA/t-SNE plots saved under results_longwin/")

if __name__=="__main__":
    main()
