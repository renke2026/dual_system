"""Individual reflection outputs and fixed-length persistence over ten archived workdays."""
import argparse
import json
from pathlib import Path
from string import ascii_lowercase

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from analyze import ARMS, read_json
from behavioral_stability import nightly_reflection_records
from compare_charging_minutes import OUTPUT as OVERLAP
from figure import ARM, INK, configure, require_matplotlib_panel_alignment
from figure6_multiday import DAYS, OUT, PARAMETERS, ROOT, source_data


NAME = 'figure6_individual_persistence'
PHYSICAL = 'ten_day_metered_charging_overlap'
ORIENTATIONS = {
    'COST_MINIMIZER': ('成本优先', '#267587'),
    'RANGE_PROTECTOR': ('续航优先', '#DC924B'),
    'CONVENIENCE_FIRST': ('便利优先', '#A9BBCB'),
}
HORIZON = 5
TOL = 1e-10


def assemble_states(baseline):
    folder = Path(baseline['arm_manifests']['full']['path']).parent
    ids = sorted(read_json(folder/'run_manifest.json')['decision_population']['selected_vehicle_ids'])
    snap = pd.read_csv(folder/'repeated_driver_states.csv')
    replies = nightly_reflection_records(folder, ids, snap)
    snapshots = snap.set_index(['phase','day','driver']).sort_index()
    states = {'orientation': np.vstack((replies.closing.unstack().loc[1,ids],
                                        replies.after.unstack().loc[DAYS,ids]))}
    if set(np.unique(states['orientation'])) != set(ORIENTATIONS):
        raise ValueError('Check the palette against the actual reflection categories')
    journal = pd.read_csv(folder/'agent_evolution.csv')
    for name, col in [('price_sensitivity','PriceSens'),('anxiety','Anxiety')]:
        old = snapshots.loc['closing', name].unstack().loc[DAYS,ids].to_numpy()
        change = replies['delta_'+name].unstack().loc[DAYS,ids].to_numpy()
        after = np.clip(old + change, 0, 1)
        journal_values = journal.pivot(index='Day',columns='Agent_ID',values='New_'+col).loc[DAYS,ids]
        np.testing.assert_allclose(after, journal_values, rtol=0, atol=.000501)
        np.testing.assert_allclose(after[:-1], snapshots.loc['opening',name].unstack().loc[DAYS[1:],ids],
                                   rtol=0, atol=TOL)
        states[name] = np.vstack((old[0],after))
        np.testing.assert_allclose(np.abs(np.diff(states[name], axis=0)).mean(axis=1),
                                   baseline['nightly_preferences'][name]['mean_absolute_update'], rtol=0, atol=TOL)
    writes = replies.rules.unstack().loc[DAYS,ids]
    roles = snapshots.loc[('opening',1),'role'].loc[ids]
    bought = snapshots.loc['closing','bought_kwh'].unstack().loc[DAYS,ids].gt(0)
    ledgers = pd.read_csv(ROOT/'results_scheduled/driver_days.csv')
    metered = {arm:ledgers[ledgers.arm.eq(arm)].pivot(index='day',columns='driver',values='kwh')
               .loc[DAYS,ids].gt(0) for arm in ARMS}
    np.testing.assert_array_equal(bought, metered['full'])
    np.testing.assert_array_equal(bought.loc[1], metered['daily_reset'].loc[1])
    return ids, states, roles, bought, int(writes.loc[6:10].gt(0).any(axis=0).sum())


def equality(a, b):
    if a.dtype.kind in 'OUS':
        return a == b
    return np.abs(a-b) <= TOL


def summarize(ids, states, roles, bought, late_writers, archive):
    n = len(ids)
    nights = list(range(11))
    horizons = {}
    day1 = bought.loc[1].to_numpy()
    groups = {'all':np.ones(n,dtype=bool), 'private':roles.eq('COMMUTER').to_numpy(),
              'operating':roles.eq('GIG_WORKER').to_numpy(), 'day1_chargers':day1,
              'day1_nonchargers':~day1}
    for h in (3,HORIZON):
        eligible = list(range(11-h))
        kept = {key:np.stack([equality(x[t:t+h+1], x[t]).all(axis=0) for t in eligible])
                for key,x in states.items()}
        kept['joint'] = np.logical_and.reduce(list(kept.values()))
        horizons[str(h)] = {}
        for label, mask in groups.items():
            horizons[str(h)][label] = dict(n=int(mask.sum()),start=eligible,
                                           kept={k:v[:,mask].sum(axis=1).tolist() for k,v in kept.items()})
    s = states['orientation']
    changed = s[1:] != s[:-1]
    np.testing.assert_array_equal(changed.sum(axis=1), archive['reflections']['changed_orientation'])
    exposure = {}
    for group,mask in {**groups,'never_charged':~bought.any().to_numpy()}.items():
        exposure[group] = {'vehicles':int(mask.sum()), 'changed_first_night':int(changed[0,mask].sum()),
                           'changed_first_then_held_nine_nights':
                               int((changed[0,mask] & ~changed[1:,mask].any(axis=0)).sum())}
    result = dict(vehicles=n, seed=archive['seed'], nights=nights, sources=archive['arm_manifests'],
                  protocol_sha256=archive['protocol_sha256'], changed=changed.sum(axis=1).tolist(),
                  categories_by_night={label:(s==label).sum(axis=1).tolist() for label in ORIENTATIONS},
                  by_horizon=horizons, metered_exposure=exposure, later_distinct_rule_writers=late_writers,
                  method='Same 320 drivers at every start. A start is night 0 (configured initial value) or a '
                         'completed reflection. Its output must equal the output of every subsequent night '
                         'for the full stated horizon. Later starts without full follow-up are not scored. '
                         'Floating-point tolerance 1e-10 only. Zero changes and drivers who never charged '
                         'remain in the fixed cohort. Five-night horizon is half of the observed ten nights; '
                         'three nights is a sensitivity check. Display order uses positive metered charging '
                         'on the common first day, then first-night categories, then driver ID, frozen thereafter. '
                         'Never-charged is a retrospective cross-check on all ten days, not a selection criterion. '
                         'These are post-hoc finite-horizon descriptions.')
    category_order = {value:j for j,value in enumerate(ORIENTATIONS)}
    order = sorted(range(n), key=lambda j: (not day1[j], category_order[s[1,j]], ids[j]))
    if len(set(order)) != n:
        raise ValueError('Figure columns must correspond one-to-one to assigned drivers')
    source = pd.MultiIndex.from_product([nights,range(1,n+1)],names=['night','display_column']).to_frame(index=False)
    source['driver'] = np.tile(np.asarray(ids)[order],len(nights))
    source['role'] = np.tile(roles.to_numpy()[order],len(nights))
    source['charged_on_shared_day1'] = np.tile(day1[order],len(nights))
    for k,x in states.items():
        source[k] = x[:,order].ravel()
    return result, order, source


def heading(ax, letter, title, detail=None, height=1.19):
    ax.text(0,height,letter, transform=ax.transAxes, fontsize=10, fontweight='bold',va='baseline')
    ax.annotate(title, (0,height), xycoords='axes fraction', xytext=(12,0), textcoords='offset points',
                annotation_clip=False,fontsize=8.4,fontweight='bold',ha='left',va='baseline')
    if detail:
        ax.text(0,1.064,detail,transform=ax.transAxes,fontsize=6.65,color='#526370',va='baseline')


def individual_sequences(ax, states, order, result):
    categories = list(ORIENTATIONS)
    palette = [ORIENTATIONS[k][1] for k in categories]
    seq = states['orientation'][:,order]
    codes = np.zeros_like(seq,dtype=int)
    for j,k in enumerate(categories):
        codes[seq==k]=j
    # Join only adjacent same-colour cells within a row. Thin one-driver switches stay at their actual width.
    for t,row in enumerate(codes):
        edges = np.r_[0, np.flatnonzero(row[1:] != row[:-1])+1, len(row)]
        for left,right in zip(edges[:-1],edges[1:],strict=True):
            ax.barh(t,right-left,left=left+.5,height=.91,color=palette[row[left]],linewidth=0)
    night, col = np.nonzero(seq[2:] != seq[1:-1])
    ax.scatter(col+1,night+2,s=12,marker='D',facecolors='none',edgecolors=INK,lw=.7,zorder=3)
    n_charged = result['metered_exposure']['day1_chargers']['vehicles']
    n_other = len(order)-n_charged
    ax.axvline(n_charged+.5,lw=1.2,color='white')
    ax.set(xlim=(.5,len(order)+.5),ylim=(10.55,-.58),yticks=range(11),
           xticks=[(n_charged+1)/2,n_charged+(n_other+1)/2],
           xticklabels=[f'首日有充电记录（{n_charged} 辆）',f'首日无充电记录（{n_other} 辆）'],
           xlabel='每列为同一辆车，组内按首夜取向排序')
    ax.tick_params(axis='x',length=0,pad=4)
    ax.set_yticklabels(['初始']+[str(t) for t in DAYS]); ax.set_ylabel('夜间反思轮次')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0)
    handles = [Patch(facecolor=ORIENTATIONS[k][1],label=ORIENTATIONS[k][0]) for k in categories]
    handles.append(Line2D([],[],ls='none',marker='D',ms=3.4,mfc='none',mec=INK,mew=.7,
                          label='第 2 夜起的改选'))
    ax.legend(handles=handles,ncol=4,loc='lower left',bbox_to_anchor=(0,1.015),
              fontsize=6.85,handlelength=1.15,columnspacing=1.3,handletextpad=.42,borderaxespad=0)
    ax.text(1.037,1.016,'改选（辆）',ha='center',va='bottom',transform=ax.transAxes,fontsize=6.4,color='#526370')
    for t,count in enumerate([None]+result['changed']):
        ax.text(1.037,t,'—' if count is None else str(count),va='center',ha='center',
                transform=ax.get_yaxis_transform(),fontsize=6.35,color=INK)


def nightly_orientation_curves(ax, result):
    nights = result['nights']
    counts = result['categories_by_night']
    np.testing.assert_array_equal(np.sum(list(counts.values()), axis=0), np.full(len(nights), result['vehicles']))
    styles = {'COST_MINIMIZER': ('#206D80', 'o', '-', 5.8),
              'RANGE_PROTECTOR': ('#AD5D27', '^', '--', -4.4),
              'CONVENIENCE_FIRST': ('#53697D', 's', '-.', -3.2)}
    ticks = [0, 80, 160, 240, 320]
    ax.set(xlim=(-.17, 11.80), ylim=(-12, 331), xticks=nights, xticklabels=['初始', *DAYS],
           yticks=ticks, ylabel='车辆数', xlabel='夜间反思轮次')
    ax.spines['left'].set_bounds(0, 320)
    ax.spines['bottom'].set_bounds(0, 10)
    ax.hlines(ticks, nights[0], nights[-1], color='#DEE5E8', linewidth=.5, zorder=0)
    for key, (color, marker, style, offset) in styles.items():
        values = counts[key]
        ax.plot(nights, values, color=color, marker=marker, ls=style, lw=1.42, ms=3.5,
                mfc='white' if key == 'RANGE_PROTECTOR' else color, mew=.85, zorder=3)
        ax.annotate(f'{ORIENTATIONS[key][0]}  {values[-1]} 辆', (nights[-1],values[-1]),
                    xytext=(13,offset), textcoords='offset points', ha='left', va='center',
                    fontsize=7.25, color=color, arrowprops=dict(arrowstyle='-', color=color,
                    lw=.65, shrinkA=2, shrinkB=2))
    # Row labels share the data's x positions; a switch is a within-driver comparison.
    y = -.178
    ax.text(-.013, y, '改选（辆）', transform=ax.transAxes, ha='right', va='center',
            fontsize=6.25, color=INK)
    for night, value in zip(nights, ['—', *result['changed']], strict=True):
        ax.text(night, y, str(value), transform=ax.get_xaxis_transform(), ha='center',
                va='center', fontsize=6.75, color=INK)
    ax.xaxis.set_label_coords((5+.17)/(11.80+.17), -.278)


def plot_figure(archive, states, result, order, *, curves=False):
    configure()
    mpl.rcParams.update({'font.family':['Arial','Microsoft YaHei','DejaVu Sans'],
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(183/25.4,142/25.4))
    grid=fig.add_gridspec(2,2,left=.098,right=.922,top=.888,bottom=.16,hspace=.73,wspace=.415,
                          height_ratios=[1.47,1])
    a,b,c=fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    if curves:
        heading(a,'a','夜间反思后的充电取向', '320 辆车的初始取向均为便利优先', height=1.182)
        nightly_orientation_curves(a,result)
    else:
        heading(a,'a','320 名驾驶员夜间反思后的充电取向',height=1.182)
        individual_sequences(a,states,order,result)
    heading(b,'b','驾驶偏好的每夜调整幅度','全部 320 辆车，包括当夜未调整者')
    c_detail = '连续五夜均保持窗口开始前的状态' if curves else '每个起点均向后观察五次反思'
    heading(c,'c','充电取向与偏好的五夜保持率',c_detail)
    for ax in (b,c):
        ax.grid(axis='y',linewidth=.46,color='#DAE2E6')
    b.set(xticks=DAYS,xlim=(.7,10.3),ylim=(0,.025),yticks=[0,.005,.01,.015,.02,.025],
          xlabel='夜间反思轮次',ylabel='平均绝对调整量')
    for name,(label,color,marker,style) in PARAMETERS.items():
        vals=archive['nightly_preferences'][name]['mean_absolute_update']
        b.plot(DAYS,vals,label=label,color=color,ls=style,marker=marker,ms=3.15,lw=1.35)
        b.annotate(f'{vals[-1]:.4f}',(10,vals[-1]),xytext=(8,0),textcoords='offset points',
                   ha='left',va='center',color=color,fontsize=6.25)
    b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.315),fontsize=6.7,
             handlelength=1.6,handletextpad=.4,columnspacing=1.1)
    h=result['by_horizon'][str(HORIZON)]['all']
    series=(('orientation','充电取向','#206576','o','-'),('anxiety','续航焦虑','#B76C45','^','--'),
            ('price_sensitivity','价格敏感度','#346E91','s','-.'),('joint','三项同时保持','#545563','D',':'))
    for name,label,color,marker,style in series:
        y=100*np.asarray(h['kept'][name])/h['n']
        c.plot(h['start'],y,color=color,label=label,ms=3.3,marker=marker,ls=style,lw=1.3,
               mfc='white' if name=='joint' else color,mew=.75)
    window_ticks = [f'{t+1}–{t+HORIZON}' for t in h['start']] if curves else ['初始','1','2','3','4','5']
    xlabel = '五夜观察窗口（夜）' if curves else '观察起点（夜间反思轮次）'
    c.set(xlim=(-.12,5.12),xticks=h['start'],xticklabels=window_ticks,
          ylim=(0,106),yticks=[0,25,50,75,100],xlabel=xlabel,ylabel='随后五夜保持原值的车辆（%）')
    c.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.315),fontsize=6.65,
             handlelength=1.7,handletextpad=.4,columnspacing=1.1)
    export(fig,[a,b,c],f'{NAME}_curves' if curves else NAME)


def metered_days(archive):
    trace=read_json(OVERLAP)
    if trace['sources'] != archive['arm_manifests']:
        raise ValueError('Charging and reflection panels have different source runs')
    out = {}
    for arm in ARMS:
        rows = [r for r in trace['arms'][arm]['all']['pairs'] if r['later']==r['earlier']+1]
        if [r['later'] for r in rows] != DAYS[1:]:
            raise ValueError('Expected nine adjacent-day comparisons')
        both = np.array([r['hourly_intersection'] for r in rows])
        either = np.array([r['hourly_union'] for r in rows])
        if both.shape != (9,24) or either.shape != both.shape or (both<0).any() or (either<both).any():
            raise ValueError('Invalid metered vehicle-minute counts')
        np.testing.assert_array_equal(both.sum(axis=1), [r['intersection'] for r in rows])
        np.testing.assert_array_equal(either.sum(axis=1), [r['union'] for r in rows])
        out[arm] = both, either
    return out


def overlap_percent(both, either):
    return np.divide(100.*both, either, out=np.full_like(both,np.nan,dtype=float), where=either>0)


def plot_meter(archive):
    counts = metered_days(archive)
    configure()
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,78/25.4))
    fig.subplots_adjust(left=.076,right=.968,top=.84,bottom=.325,wspace=.20)
    cmap=LinearSegmentedColormap.from_list('charging_repeat',['#FCF2DF','#F3CB91','#DB976B','#B36855','#853F44'])
    cmap.set_bad('#E5E9EB')
    for ax,arm,letter,label in zip(axes,ARMS,'ab',('保留跨日经验','每日重置经验'),strict=True):
        observed = overlap_percent(*counts[arm])
        mesh=ax.pcolormesh(np.arange(25),np.arange(1.5,11),observed,cmap=cmap,vmin=0,vmax=100,shading='flat')
        ax.axhspan(.5,1.5,facecolor='#E5E9EB',edgecolor='none')
        for y in np.arange(1.5,10): ax.axhline(y,lw=.48,color='white')
        ax.text(12,1,'首日无前一日可比较',fontsize=6.1,ha='center',va='center',color='#5E6970')
        ax.set(xlim=(0,24),ylim=(10.5,.5),xticks=[0,6,12,18,24],yticks=DAYS,xlabel='时刻（小时）')
        heading(ax,letter,label,height=1.10)
    axes[0].set_ylabel('重复工作日')
    cax=fig.add_axes((.28,.128,.47,.037))
    cb=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=[0,25,50,75,100])
    cb.outline.set_visible(False)
    cb.set_label('同车同一分钟的充电重合率（%）',fontsize=7.0,labelpad=2)
    export(fig,list(axes),PHYSICAL)


def meter_line(ax, x, y, arm, *, linewidth=1.45, markersize=3.1):
    label, color, style, marker = ARM[arm]
    ax.plot(x, y, label=label, color=color, ls=style, marker=marker, lw=linewidth,
            ms=markersize, mew=.7, mfc='white' if arm=='daily_reset' else color)


def plot_meter_curves(archive):
    counts = metered_days(archive)
    configure()
    hours = np.arange(24)+.5  # Points represent complete hourly intervals.
    fig, (by_day, by_hour) = plt.subplots(1,2,figsize=(183/25.4,80/25.4))
    fig.subplots_adjust(left=.093,right=.976,top=.805,bottom=.319,wspace=.25)
    heading(by_day,'a','逐日充电重合率', '每个点比较该日与前一日',height=1.22)
    heading(by_hour,'b','逐时充电重合率', '按小时汇总九对相邻工作日',height=1.22)
    for arm,(both,either) in counts.items():
        meter_line(by_day,DAYS[1:],overlap_percent(both.sum(axis=1),either.sum(axis=1)),arm)
        meter_line(by_hour,hours,overlap_percent(both.sum(axis=0),either.sum(axis=0)),arm)
    by_day.set(xlim=(1.75,10.25),xticks=DAYS[1:],xlabel='重复工作日',ylabel='充电分钟重合率（%）')
    by_hour.set(xlim=(0,24),xticks=[0,6,12,18,24],xlabel='时刻（小时）')
    for ax in (by_day,by_hour):
        ax.set(ylim=(0,103),yticks=[0,25,50,75,100])
        ax.grid(axis='y',color='#DFE5E8',lw=.5)
    handles, labels = by_day.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.51,.040),
               handlelength=2.2,handletextpad=.5,columnspacing=2.6,fontsize=7.45)

    # The PDF also retains all 432 hourly rates from the original two day-by-hour panels.
    detail, grid = plt.subplots(3,3,figsize=(183/25.4,151/25.4),sharex=True,sharey=True)
    detail.subplots_adjust(left=.105,right=.974,bottom=.16,top=.857,hspace=.53,wspace=.22)
    detail.text(.105,.945,'相邻工作日的逐时充电重合率',ha='left',fontsize=10.4,fontweight='bold')
    for i,(ax,later) in enumerate(zip(grid.flat,DAYS[1:],strict=True)):
        heading(ax,ascii_lowercase[i],f'第 {later-1} 日与第 {later} 日',height=1.065)
        for arm,(both,either) in counts.items():
            meter_line(ax,hours,overlap_percent(both[i],either[i]),arm,linewidth=1.05,markersize=2)
        ax.set(xlim=(0,24),xticks=[0,6,12,18,24],ylim=(0,104),yticks=[0,50,100])
        ax.grid(axis='y',color='#DFE5E8',lw=.43)
        if i%3==0:
            ax.set_ylabel('重合率（%）',fontsize=7)
        if i//3==2:
            ax.set_xlabel('时刻（小时）',fontsize=7)
    detail.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.52,.020),
                  handlelength=2.2,handletextpad=.5,columnspacing=2.6,fontsize=7.45)
    export(fig,[by_day,by_hour],f'{PHYSICAL}_curves',extra_page=(detail,list(grid.flat)))


def check_layout(fig, axes, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list(ascii_lowercase[:len(axes)]),tolerance_pt=1.5,strict=True,
                                       require_panel_labels=True,json_out=ROOT/'qa'/f'{name}_alignment.json')


def export(fig, axes, name, *, extra_page=None):
    check_layout(fig,axes,name)
    if extra_page is None:
        fig.savefig(OUT/f'{name}.pdf')
    else:
        detail,detail_axes = extra_page
        check_layout(detail,detail_axes,name+'_hourly')
        with PdfPages(OUT/f'{name}.pdf') as pdf:
            pdf.savefig(fig)
            pdf.savefig(detail)
        plt.close(detail)
    fig.savefig(OUT/f'{name}.svg')
    fig.savefig(OUT/f'{name}.png',dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curves',action='store_true',help='Export the line-chart views of the unchanged workday records')
    args = parser.parse_args()
    archive=source_data()
    ids,states,roles,bought,writers=assemble_states(archive)
    result,order,source=summarize(ids,states,roles,bought,writers,archive)
    if args.curves:
        original = OUT/f'{NAME}.json'
        if original.exists() and result != read_json(original):
            raise ValueError('Line figures no longer match the saved study counts')
        plot_figure(archive,states,result,order,curves=True)
        plot_meter_curves(archive)
        return
    plot_figure(archive,states,result,order)
    plot_meter(archive)
    (OUT/f'{NAME}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    source.to_csv(OUT/f'{NAME}.csv',encoding='utf-8-sig',float_format='%.12g',index=False)


if __name__=='__main__':
    main()
