"""Make the two additional vector figures for the main-run LaTeX section."""
import matplotlib
matplotlib.use("Agg")
from figure_private_main import BLUE, TEAL, GRID, FIG, records
from matplotlib import pyplot as plt


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    for i, row in enumerate(records("rounds"), 1):
        lo, hi, acc, chance = [100*float(row[k]) for k in ("low","high","accuracy","chance")]
        ax.vlines(i-.05, lo, hi, color=TEAL, linewidth=2)
        ax.scatter(i-.05, acc, color=TEAL, s=60, label="Observed and 95% CI" if i==1 else None)
        ax.scatter(i+.05, chance, marker="D", facecolor="white", edgecolor=BLUE,
                   label="Uniform legal choice" if i==1 else None)
    ax.set(xticks=[1,2,3], xticklabels=["Round 1","Round 2","Round 3"], xlim=(.5,3.5),
           ylim=(15,57), ylabel="Correct ordinary ballots (%)")
    ax.legend(frameon=False,loc="upper left")
    ax.grid(axis="y",color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(FIG/"08-round-benchmark.pdf")
    plt.close(fig)

    rows = {r["metric"]:r for r in records("matched_contrasts") if r["comparison"]=="imposter_FS_70B"}
    fig, ax=plt.subplots(figsize=(7,3.1), layout="constrained")
    metrics=[("r1_exact","Exact first guess"),("exact","Exact guess across all turns"),
             ("vote","Detector vote accuracy"),("imposter_win","Imposter win rate")]
    for y,(metric,label) in enumerate(metrics):
        r=rows[metric]
        lo,hi,est=[100*float(r[k]) for k in ("low","high","difference")]
        ax.hlines(y,lo,hi,color=BLUE,linewidth=2)
        ax.scatter(est,y,s=46,color=BLUE)
    ax.axvline(0,ls="--",lw=1,color="#687575")
    ax.set(yticks=range(len(metrics)),yticklabels=[label for _,label in metrics],
           ylim=(3.6,-.6),xlim=(-13,36),xlabel="Few-shot minus zero-shot (percentage points)")
    ax.spines[["right","top","left"]].set_visible(False)
    ax.grid(axis="x",color=GRID)
    ax.set_axisbelow(True)
    fig.savefig(FIG/"09-70b-fewshot.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
