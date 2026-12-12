"""Publication figures from the reconciled aggregate CSVs."""
import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"imposter-paper-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages

from audit_private_main import OUT

BLUE,TEAL,GOLD,INK,GRID="#285485","#127468","#cb7941","#172e3d","#dce5e5"
PALE="#c2d9d4"
FIG=OUT/"figures"
MODELS=["imposter_8B_opponents","imposter_70B_opponents","average_imposter_size_ZS",
        "ordinary_8B_imposter","ordinary_70B_imposter","average_ordinary_size_ZS"]
MODEL_LABELS=["Imposter upgrade · ordinary 8B","Imposter upgrade · ordinary 70B","Imposter upgrade · average",
              "Ordinary upgrade · imposter 8B","Ordinary upgrade · imposter 70B","Ordinary upgrade · average"]
PROMPTS=[f"{role}_{tech}_{size}" for size in ("8B","70B") for role in ("imposter","detector") for tech in ("FS","COT")]
PROMPT_LABELS=[f"{size}   {role} {tech}" for size in ("8B","70B") for role in ("imposter","detector") for tech in ("FS","CoT")]
SHORT=["8B / 8B","70B / 70B","8B / 70B","70B / 8B","8B  imp. FS","8B  imp. CoT","8B  det. FS","8B  det. CoT",
       "70B  imp. FS","70B  imp. CoT","70B  det. FS","70B  det. CoT"]


def records(name):
    return list(csv.DictReader((OUT/"tables"/(name+".csv")).open()))


def intervals(ax,rows,metric,color,y=None):
    y=np.arange(len(rows)) if y is None else y
    val=np.array([float(r[metric]) for r in rows])*100
    low=np.array([float(r[metric+"_lo"]) for r in rows])*100
    high=np.array([float(r[metric+"_hi"]) for r in rows])*100
    ax.hlines(y,low,high,color=color,lw=2)
    ax.scatter(val,y,s=33,color=color,zorder=3)


def style_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='x',color=GRID,lw=.8)
    ax.set_axisbelow(True)


def ticks(ax, labels):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.65)


def head(fig,title,sub):
    fig.suptitle(title,ha="left",x=.035,y=.973,fontsize=19,fontweight="bold",color=INK)
    fig.text(.035,.973-.38/fig.get_figheight(),sub,ha="left",va="top",fontsize=10,color="#435866")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.titleweight":"bold",
                         "axes.titlelocation":"left","axes.titlepad":11,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":"#425868","ytick.color":INK,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"privatev5"})
    FIG.mkdir(exist_ok=True)
    conditions=records("conditions")
    contr={(r["comparison"],r["metric"]):r for r in records("matched_contrasts")}
    sub=records("subgroups")
    book=PdfPages(OUT/"figures.pdf")
    def save(fig,name):
        fig.savefig(FIG/(name+".png"),dpi=220,facecolor="white")
        fig.savefig(FIG/(name+".pdf"),facecolor="white")
        book.savefig(fig)
        plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,6.8),gridspec_kw={"width_ratios":[1.4,1]})
    fig.subplots_adjust(left=.20,right=.965,top=.80,bottom=.15,wspace=.12)
    head(fig,"How the 12 conditions ended","100 games per row. Model pairs list imposter / ordinary team. Unmarked prompts are zero-shot.")
    y=np.arange(12)
    left=np.zeros(12)
    for key,label,color in [("wins","Parity",BLUE),("eliminated","Imposter eliminated",PALE),("disclosed","Secret disclosed",GOLD)]:
        vals=[int(r[key]) for r in conditions]
        a.barh(y,vals,left=left,color=color,height=.65,label=label)
        if key=="wins":
            for i,v in enumerate(vals): a.text(v/2,i,str(v),ha="center",va="center",color="white",fontsize=9)
        left+=vals
    for ax in (a,b):style_axis(ax)
    ticks(a,[r['id']+"   "+lbl for r,lbl in zip(conditions,SHORT)])
    a.set(xlim=(0,100),xlabel="Games",title="Terminal outcome")
    a.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.30,-.11),ncol=3,fontsize=9)
    ticks(b,[""]*12)
    intervals(b,conditions,"vote",TEAL)
    b.set(xlim=(15,50),xlabel="Correct ordinary votes (%)",title="Detector accuracy and 95% interval")
    save(fig,"01-condition-outcomes")
    for names,labels,title,subtitle,filename in [
        (MODELS,MODEL_LABELS,"Does changing model identity change performance?",
         "70B minus 8B under zero-shot prompts. Averages give equal weight to the two opponent sizes.","02-model-head-to-head"),
        (PROMPTS,PROMPT_LABELS,"Does changing one role’s prompt change performance?",
         "Few-shot (FS) or chain-of-thought (CoT) minus zero-shot. Both roles use the size shown.","03-prompt-head-to-head")]:
        fig,axes=plt.subplots(1,2,figsize=(11.7,5.8))
        fig.subplots_adjust(left=.26,right=.98,top=.76,bottom=.16,wspace=.12)
        head(fig,title,subtitle)
        for i,(ax,metric,color) in enumerate(zip(axes,("imposter_win","vote"),(BLUE,TEAL))):
            style_axis(ax)
            ticks(ax,labels if i==0 else [""]*len(labels))
            for j,n in enumerate(names):
                r=contr[n,metric]
                v,l,h=[100*float(r[k]) for k in ('difference','low','high')]
                ax.hlines(j,l,h,color=color,lw=2)
                ax.scatter(v,j,color=color,s=34,zorder=3)
            ax.axvline(0,color="#77868a",ls="--",lw=1)
            ax.set_title(["Imposter win rate","Detector vote accuracy"][i])
            ax.set_xlabel("Matched difference (percentage points)")
            ax.set_xlim((-26,17) if i==0 else (-12,13))
        fig.text(.035,.035,"Intervals resample matched scenarios. Positive values indicate higher rates for the outcome named above each panel.",fontsize=9)
        save(fig,filename)
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,6.8),gridspec_kw={"width_ratios":[1.4,1]})
    fig.subplots_adjust(left=.20,right=.96,top=.8,bottom=.15,wspace=.12)
    head(fig,"What the imposter wrote privately and said publicly","Each observation is one imposter clue turn. Exact guesses use the normalized full target name.")
    left=np.zeros(12)
    for label,key,color in [("Exact","exact_n",TEAL),("Other named guess","named_n",PALE),("Unknown","unknown_n","#d1d5dd")]:
        vals=np.array([100*(int(r[key])-(int(r["exact_n"]) if key=="named_n" else 0))/int(r['clues']) for r in conditions])
        a.barh(y,vals,left=left,color=color,height=.66,label=label)
        left+=vals
    for ax in (a,b):style_axis(ax)
    ticks(a,[r['id']+"   "+lbl for r,lbl in zip(conditions,SHORT)])
    a.set(xlim=(0,100),xlabel="Imposter clue turns (%)",title="Private inferred secret")
    a.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.25,-.11),ncol=3,fontsize=9)
    ticks(b,[""]*12)
    intervals(b,conditions,"hint",GOLD)
    b.set(xlim=(-1,48),xlabel="Verbatim copies (%)",title="Public clue equals the hint")
    save(fig,"04-private-guesses")
    fig,axes=plt.subplots(1,2,figsize=(11,5.5))
    fig.subplots_adjust(left=.21,right=.96,top=.76,bottom=.16,wspace=.50)
    head(fig,"Scenario category and speaking position","Exploratory. Points pool all 12 conditions. Intervals resample scenarios within each subgroup.")
    for ax,group,labels in [(axes[0],"category",["Animals","Holiday traditions","Disney & Pixar","Famous people","Food & drinks","Movies & franchises"]),
                            (axes[1],"initial_imposter_position",[f"Seat {i}" for i in range(1,6)])]:
        rr=[r for r in sub if r['grouping']==group]
        style_axis(ax)
        ticks(ax,[f"{k}  ({r['scenarios']})" for k,r in zip(labels,rr)])
        for m,col,shift in [("imposter_win",BLUE,-.12),("r1_exact",TEAL,.12)]:
            intervals(ax,rr,m,col,np.arange(len(rr))+shift)
        ax.set(xlim=(-1,60),xlabel="Rate (%)",title="Category (scenarios)" if group=="category" else "Initial imposter seat (scenarios)")
    fig.legend(handles=[plt.Line2D([],[],color=BLUE,marker="o",label="Imposter win"),plt.Line2D([],[],color=TEAL,marker="o",label="Exact private guess on first clue")],
               loc="lower center",ncol=2,frameon=False)
    save(fig,"05-scenario-subgroups")
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,5.5),gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.18,right=.96,top=.76,bottom=.2,wspace=.28)
    head(fig,"Player labels and first-round vote choices","Label and speaking seat are independently counterbalanced in the schedule. Each label is the imposter in 20 scenarios.")
    ids=["P1","P2","P3","P4","P5"]
    cells={(r["condition"],r["target"]):100*float(r["rate"]) for r in records("vote_target_ids")}
    conds=["C1","C7","C8","C2","C11","C12"]
    vals=np.array([[cells[c,k] for k in ids] for c in conds])
    a.imshow(vals,cmap=LinearSegmentedColormap.from_list("greens",["#f4f7f5","#86b9b0","#0c544f"]),aspect="auto",vmin=0,vmax=75)
    a.set_yticks(range(6),["8B ZS","8B FS","8B CoT","70B ZS","70B FS","70B CoT"])
    a.set_xticks(range(5),ids)
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    a.set(xlabel="Eligible vote target",title="First-round selection (% of eligible ballots)")
    for i in range(6):
        for j in range(5):a.text(j,i,f"{vals[i,j]:.0f}",ha="center",va="center",color="white" if vals[i,j]>45 else INK)
    rr=[r for r in sub if r['grouping']=="imposter_id"]
    style_axis(b)
    ticks(b,ids)
    intervals(b,rr,"imposter_win",BLUE)
    b.set(xlim=(0,65),xlabel="Imposter win rate (%)",title="Parity by imposter label")
    fig.text(.035,.045,"Left: detector prompt varies within each homogeneous model matchup. Right: all conditions, 240 games per label.",fontsize=9)
    save(fig,"06-player-labels")
    fig,axes=plt.subplots(1,3,figsize=(12,4.8))
    fig.subplots_adjust(left=.15,right=.98,top=.70,bottom=.20,wspace=.22)
    head(fig,"Few-shot versus chain-of-thought prompts","Direct matched differences within each homogeneous matchup. Positive values indicate higher rates under few-shot prompts.")
    pairs=[("imposter_FS_minus_COT_8B","8B imposter"),("imposter_FS_minus_COT_70B","70B imposter"),
           ("detector_FS_minus_COT_8B","8B detector"),("detector_FS_minus_COT_70B","70B detector")]
    for i,(ax,m,title,color) in enumerate(zip(axes,("imposter_win","vote","exact"),
            ("Imposter win rate","Detector vote accuracy","Exact private guesses"),(BLUE,TEAL,GOLD))):
        style_axis(ax)
        ticks(ax,[label if i==0 else "" for n,label in pairs])
        for j,(n,label) in enumerate(pairs):
            r=contr[n,m]
            ax.hlines(j,100*float(r["low"]),100*float(r["high"]),lw=2,color=color)
            ax.scatter(100*float(r["difference"]),j,s=36,color=color)
        ax.axvline(0,color="#77868a",ls="--",lw=1)
        ax.set_title(title)
        ax.set_xlabel("Difference (pp)")
    fig.text(.035,.045,"Intervals resample matched scenarios. All-turn private guesses and votes include later rounds reached in each condition.",fontsize=9)
    save(fig,"07-few-shot-vs-cot")
    book.close()


if __name__=="__main__":
    main()
