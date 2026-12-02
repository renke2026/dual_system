"""Visualize within-driver changes in two matched ten-day closed-loop simulations."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SKILL = Path.home() / '.codex/skills/nature-figure/scripts'
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment


ARM = {'full': ('保留跨日经验', '#156882', '-', 'o'),
       'daily_reset': ('每日重置经验', '#606672', '--', 's')}
INK = '#26323a'


def configure():
    mpl.rcParams.update({'font.family': ['Arial', 'Microsoft YaHei', 'DejaVu Sans'],
                         'font.size': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.labelsize': 7.4, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8,
                         'axes.labelpad': 3, 'text.color': INK, 'axes.labelcolor': INK,
                         'axes.edgecolor': '#56636c', 'xtick.color': '#56636c', 'ytick.color': '#56636c',
                         'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .55,
                         'xtick.major.width': .55, 'ytick.major.width': .55, 'xtick.major.size': 2.8,
                         'ytick.major.size': 2.8, 'legend.frameon': False, 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white', 'axes.axisbelow': True})


def title(ax, letter, words):
    ax.text(0, 1.10, letter, fontsize=10, weight='bold', ha='left', va='baseline', transform=ax.transAxes)
    ax.annotate(words, xy=(0,1.10), xycoords='axes fraction', xytext=(13,0), textcoords='offset points',
                fontsize=8.1, fontweight='bold', ha='left', va='baseline', annotation_clip=False)


def energy_difference(fig, ax, profiles):
    fleet = profiles[profiles.role.eq('all')]
    full, reset = (fleet[fleet.arm.eq(arm)].pivot(index='day', columns='hour_start',values='mean_kwh_per_driver')
                   for arm in ARM)
    delta = full.subtract(reset)
    assert list(delta.index)==list(range(1,11)) and list(delta.columns)==list(range(24))
    assert np.isfinite(delta).all().all() and delta.iloc[0].eq(0).all()
    vmax = max(.01, float(np.max(np.abs(delta))))
    cmap = LinearSegmentedColormap.from_list('signed_energy', ['#90421d','#edb58c','#fafafa','#9ac7d2','#155c79'])
    mesh = ax.pcolormesh(np.arange(25), np.arange(.5,11), delta, cmap=cmap,
                         norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax), linewidth=0, edgecolors='none')
    ax.set(xlim=(0,24), ylim=(10.5,.5), xticks=np.arange(0,25,6), yticks=[1,2,4,6,8,10],
           xlabel='时刻（小时）', ylabel='工作日')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#98a7af')
    box=ax.get_position()
    ca=fig.add_axes([box.x0+.12*box.width,box.y0-.102,.76*box.width,.014])
    cb=fig.colorbar(mesh, cax=ca,orientation='horizontal')
    cb.locator=MaxNLocator(nbins=4, symmetric=True, min_n_ticks=3)
    cb.update_ticks()
    ticks=[t for t in cb.get_ticks() if abs(t)<=vmax+1e-12]
    cb.set_ticks(ticks if len(ticks)>=3 else [-vmax,0,vmax])
    cb.outline.set_visible(False)
    cb.set_label('保留减重置（kWh/车）', labelpad=1.4)


def day_to_day(ax, stats, cohort, upper):
    for arm,(name,color,ls,mk) in ARM.items():
        p=stats[stats.arm.eq(arm)&stats.cohort.eq(cohort)&stats.day.gt(1)].sort_values('day')
        if len(p)!=9 or p.n.nunique()!=1:
            raise ValueError('Incomplete daily vehicle summaries')
        x=p.day.to_numpy(); low=p.q25.to_numpy(); mean=p['mean'].to_numpy(); high=p.q75.to_numpy()
        ax.fill_between(x, low, high, color=color, alpha=.16, lw=0, zorder=1)
        ax.plot(x, high, ls=ls, color=color, alpha=.58, lw=.55, zorder=2)
        # The interval describes drivers, the line their arithmetic mean, including zero-change drivers.
        ax.plot(x, mean, label=name, color=color, ls=ls, lw=1.2, marker=mk,
                ms=4.5 if arm=='daily_reset' else 2.9,
                mfc='none' if arm=='daily_reset' else color, mew=.65, zorder=4 if arm=='daily_reset' else 3)
    ax.set(xlim=(1.65,10.35), xlabel='工作日', ylabel='逐时电量的相邻日绝对差（kWh）', xticks=[2,4,6,8,10])
    ax.set_ylim(-.025*upper,upper)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.grid(axis='y', lw=.45, color='#e1e6e9')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.32),ncol=2,fontsize=6.7,columnspacing=.95,
              handlelength=1.7,handletextpad=.4,borderaxespad=0)


def number_with_different_hours(ax, counts):
    daily = pd.DataFrame(counts['daily_counts']).set_index('day').reindex(range(1,11),fill_value=0)
    assert list(daily.sum(axis=1).astype(int)) == [0,*counts['per_day_changed']]
    assert int(daily.sum().sum()) == counts['any_changed_vehicle_days']
    bottom = np.zeros(len(daily))
    for field, label, color in [('both_active_different_hours','两组均充电，时段有差异','#645783'),
                                ('full_only','仅保留组充电','#238095'),
                                ('reset_only','仅重置组充电','#a5aeb2')]:
        values=daily[field].to_numpy()
        ax.bar(daily.index,values,bottom=bottom,width=.67,label=label,color=color,edgecolor='white',linewidth=.4)
        bottom+=values
    ax.set(xlim=(.45,10.55),ylim=(0,max(1,1.1*bottom.max())),xticks=[1,2,4,6,8,10],
           xlabel='工作日',ylabel='车辆数')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=True,min_n_ticks=3))
    ax.grid(axis='y',lw=.45,color='#e1e6e9')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.32),ncol=2,fontsize=6.5,
              columnspacing=.8,handlelength=.9,handletextpad=.4,borderaxespad=0)


def cost_by_driver(ax, paired):
    groups=[('全部',paired),('私家车',paired[paired.role.eq('COMMUTER')]),
            ('营运车',paired[paired.role.eq('GIG_WORKER')])]
    for i,(name,group) in enumerate(groups):
        left=0
        for key,label,color,ink in [('lower','较低','#286e79','white'),('same','持平','#dce4e6',INK),
                                    ('higher','较高','#a95f3d','white')]:
            count=int(group.cost_direction.eq(key).sum())
            width=100*count/len(group)
            ax.barh(i,width,left=left,height=.54,color=color,edgecolor='white',linewidth=.6,
                    label=label if i==0 else None)
            ax.text(left+width/2,i,str(count),ha='center',va='center',color=ink,fontsize=7.1)
            left+=width
        if not np.isclose(left,100):
            raise ValueError(f'Missing cost directions in {name}')
    ax.set(xlim=(0,100),ylim=(2.62,-.62),xticks=[0,25,50,75,100],yticks=range(3),
           yticklabels=[name for name,_ in groups],xlabel='车辆占比（%）')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=3)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.32),ncol=3,fontsize=6.7,columnspacing=1,
              handlelength=1.1,handletextpad=.42,borderaxespad=0)


def main():
    out=ROOT/'results_scheduled'
    metrics=json.loads((out/'summary.json').read_text(encoding='utf8'))
    if metrics['sample']['days']!=10 or metrics['sample']['drivers']!=320:
        raise ValueError('Use the complete matched trial to render this figure')
    paired=pd.read_csv(out/'late_paired_cost.csv')
    if len(paired)!=320 or paired.driver.nunique()!=320:
        raise ValueError('Incomplete matched cost distribution')
    configure()
    fig=plt.figure(figsize=(183/25.4,147/25.4))
    grid=fig.add_gridspec(2,2,left=.105,right=.967,bottom=.155,top=.918,hspace=.85,wspace=.48)
    a,b,c,d=[fig.add_subplot(grid[row,col]) for row,col in ((0,0),(0,1),(1,0),(1,1))]
    energy_difference(fig,a,pd.read_csv(out/'hourly_profiles.csv'))
    number_with_different_hours(b,metrics['paired_charging_hours'])
    cost_by_driver(d,paired)
    daily=pd.read_csv(out/'daily_summary.csv')
    upper=max(.01,1.06*daily.loc[daily.day.gt(1),['q75','mean']].max().max())
    day_to_day(c,daily,'day1_chargers',upper)
    chargers=metrics['shared_first_day_positive_drivers']
    for ax,label,words in ((a,'a','受控车队的分时充电电量差'),(b,'b','两组充电时段不同的车辆数'),
                           (c,'c',f'首日充电的 {chargers} 辆车的相邻日变化'),
                           (d,'d','第 8–10 天的逐车成本比较')):
        title(ax,label,words)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=[a,b,c,d],panel_ids=['a','b','c','d'],strict=True,
                                       tolerance_pt=1.5,require_panel_labels=True,
                                       json_out=ROOT/'qa/scheduled_figure_alignment.json')
    target=out/'repeated_workday_adaptation'
    fig.savefig(target.with_suffix('.pdf'))
    fig.savefig(target.with_suffix('.svg'))
    fig.savefig(target.with_suffix('.png'),dpi=360)
    fig.savefig(target.with_suffix('.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    main()
