"""Publication figure for the observed time/price trade-offs and the paired estimate."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from capture import HERE,read


BLUE="#006ba4"
GREEN="#19745e"
INK="#172f3c"
MUTED="#475e68"


def figure(data, target, offers=None):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":9,
                        "axes.spines.top":False,"axes.spines.right":False,
                        "axes.edgecolor":"#a5b3ba","axes.labelcolor":INK,"text.color":INK,
                        "xtick.color":MUTED,"ytick.color":MUTED,"axes.unicode_minus":False,
                        "pdf.fonttype":42,"savefig.facecolor":"white"})
    if offers is None:
        fig,axs=plt.subplots(1,2,figsize=(9.35,3.98),sharey=True)
        fig.subplots_adjust(left=.096,right=.977,top=.81,bottom=.273,wspace=.17)
    else:
        fig = plt.figure(figsize=(9.35,6.45))
        layout = fig.add_gridspec(2, 2, height_ratios=(1.0,.62), left=.105, right=.975,
                                  top=.895, bottom=.13, wspace=.16, hspace=.78)
        left = fig.add_subplot(layout[0,0])
        axs = (left, fig.add_subplot(layout[0,1], sharey=left))
        axs[1].tick_params(labelleft=False)
        ax = fig.add_subplot(layout[1,:])
        groups = list(offers['accept_later_by_seed'].items())
        for i, (seed, item) in enumerate(groups):
            a, b = item['omitted']*100, item['visible']*100
            ax.plot([a,b],[i,i],lw=1.7,color='#b5c7ce',zorder=2)
            ax.plot(a,i,'o',ms=7.2,mfc='white',mec=BLUE,mew=1.5,zorder=3)
            ax.plot(b,i,'o',ms=6.2,mfc=BLUE,mec='white',mew=.6,zorder=4)
        ax.set_yticks(range(len(groups)),[f'{seed}（{item["offers"]} 辆）' for seed,item in groups])
        ax.set_ylim(len(groups)-.45,-.6)
        ax.set_xlim(0,100)
        ax.set_xticks([0,20,40,60,80,100]);ax.grid(axis='x',color='#dce5e8',lw=.75)
        ax.set_axisbelow(True);ax.tick_params(length=3,pad=4)
        ax.set_xlabel('接受稍后充电计划的比例（%）',fontsize=9)
        ax.set_title('(c)  不同随机种子下，System 2 对同一稍后充电计划的选择',loc='left',fontweight='bold',fontsize=10.8,pad=12)
        ax.legend(handles=[Line2D([],[],ls='',marker='o',mfc='white',mec=BLUE,mew=1.5,label='隐去立即补能预测'),
                           Line2D([],[],ls='',marker='o',mfc=BLUE,mec='white',label='提供立即补能预测')],
                  loc='lower right',bbox_to_anchor=(1,1.0),ncol=2,frameon=False,fontsize=8,
                  borderaxespad=0,columnspacing=1,handletextpad=.25)
    for price,ax in enumerate(axs):
        cells=[data["by_price_time"][f"{price}/{t}"] for t in range(3)]
        pos=list(range(3))
        for method,color,symbol,offset in (("q_fast",BLUE,"o",-.065),("mnl_fast",GREEN,"s",.065)):
            xs=[];ys=[]
            for idx,cell in enumerate(cells):
                if not cell["events"]:
                    continue
                val=cell["mean"][method]*100
                x=idx+offset
                xs.append(x); ys.append(val)
                if "ci95" in cell:
                    lo,hi=cell["ci95"][method]
                    ax.vlines(x,lo*100,hi*100,color=color,alpha=.75,lw=1.2,zorder=3)
                    ax.hlines([lo*100,hi*100],x-.037,x+.037,color=color,alpha=.75,lw=1.1,zorder=3)
            ax.plot(xs,ys,color=color,marker=symbol,linestyle="-" if method=="q_fast" else "--",
                    lw=1.4,ms=6,markeredgecolor="white",markeredgewidth=.65,zorder=4)
        labels=["<5","5–<15","≥15"]
        ax.set_xticks(pos,[f"{label}\n{cell['events']:,} 次" for label,cell in zip(labels,cells)])
        ax.set_xlim(-.35,2.35)
        ax.set_ylim(-4,105)
        ax.yaxis.set_major_locator(MultipleLocator(25))
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y",color="#dce5e8",lw=.75);ax.set_axisbelow(True)
        ax.tick_params(length=3,pad=4)
        title="(a)  最快站与最低价站的价差 ≤0.10 元/kWh" if price==0 else "(b)  最快站与最低价站的价差 >0.10 元/kWh"
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10.8,pad=10)
        ax.set_xlabel("相对最低价站节省的行驶及排队时间（分钟）",labelpad=8,fontsize=8.8)
    axs[0].set_ylabel("选择最快可开始充电的站点（%）")
    handles=[Line2D([0],[0],color=BLUE,marker="o",lw=1.5,label="System 2（Qwen）"),
             Line2D([0],[0],color=GREEN,marker="s",ls="--",lw=1.5,label="SC-MNL")]
    fig.legend(handles=handles,loc="upper center",ncol=2,bbox_to_anchor=(.52,.993),frameon=False)
    note=("误差线为按车辆重采样的 95% 区间。横轴下方为决策机会数。" if offers is None else
          "(a)、(b) 的误差线为按车辆重采样的 95% 区间。(c) 每个种子取每辆车首次可选的稍后充电计划，每种输入各询问两次。")
    fig.text(.52,.032 if offers is not None else .046,note,ha="center",size=8.3,color=MUTED)
    target.parent.mkdir(exist_ok=True,parents=True)
    for ext in ("png","pdf"):
        fig.savefig(target.with_suffix("."+ext),dpi=195 if ext=="png" else 300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=HERE/"choice_results.json")
    p.add_argument("--output",type=Path,default=HERE/"Figure_6_station_response")
    p.add_argument('--offer-input', type=Path)
    args=p.parse_args()
    figure(read(args.input),args.output, read(args.offer_input) if args.offer_input else None)
