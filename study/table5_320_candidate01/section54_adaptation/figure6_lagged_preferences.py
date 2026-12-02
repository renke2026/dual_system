"""Reanalyse the ten observed workdays using within-driver, fixed-lag preference differences."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from analyze import ARMS, checksum, read_json
from behavioral_stability import nightly_reflection_records
from figure import INK, configure, require_matplotlib_panel_alignment
from figure6_multiday import DAYS, OUT, ROOT, figure, source_data


NAME = 'figure6_multinight_lags'
PHYSICAL = 'ten_workday_battery_states'
COLORS = ['#f4f9f8', '#cfe7e4', '#9ccdc9', '#63aba9', '#347e87', '#144d65']


def paired_windows(values):
    """Ten distinct pairs per five-night window, with the same lag frequencies 4:3:2:1."""
    if values.shape[0] != 11:
        raise ValueError('Expected an initial state and ten completed reflections')
    result = {}
    per_driver = []
    for name, window in [('early', values[1:6]), ('late', values[6:11])]:
        gaps = [np.abs(window[k:] - window[:-k]) for k in range(1, 5)]
        per_driver.append(np.concatenate(gaps).mean(axis=0))
        result[name] = {'mean_over_pairs': float(per_driver[-1].mean()),
                        'mean_by_lag': [float(g.mean()) for g in gaps]}
    difference = per_driver[1] - per_driver[0]
    result['drivers_by_late_vs_early_variation'] = {
        'less': int((difference < -1e-10).sum()),
        'same': int((np.abs(difference) <= 1e-10).sum()),
        'more': int((difference > 1e-10).sum()),
    }
    return result


def preference_results(evidence):
    folder = Path(evidence['arm_manifests']['full']['path']).parent
    ids = sorted(read_json(folder / 'run_manifest.json')['decision_population']['selected_vehicle_ids'])
    snap = pd.read_csv(folder / 'repeated_driver_states.csv')
    closing = snap[snap.phase.eq('closing')]
    roles = closing[closing.day.eq(1)].set_index('driver').loc[ids].role.to_numpy()
    replies = nightly_reflection_records(folder, ids, snap)
    ev = pd.read_csv(folder / 'agent_evolution.csv')
    ev = ev[ev.Agent_ID.isin(ids)]
    result, plot_rows = {}, []
    for field, journal_name in [('anxiety', 'Anxiety'), ('price_sensitivity', 'PriceSens')]:
        old = closing.pivot(index='day', columns='driver', values=field).loc[DAYS, ids].to_numpy()
        change = replies['delta_' + field].unstack().loc[DAYS, ids].to_numpy()
        post = np.clip(old + change, 0, 1)
        values = np.vstack((old[0], post))
        from_log = ev.pivot(index='Day', columns='Agent_ID', values='New_' + journal_name).loc[DAYS, ids].to_numpy()
        np.testing.assert_allclose(post, from_log, atol=.000501, rtol=0)
        np.testing.assert_allclose(old[1:], post[:-1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.abs(np.diff(values, axis=0)).mean(axis=1),
                                   evidence['nightly_preferences'][field]['mean_absolute_update'], atol=1e-12, rtol=0)
        for lag in range(1, 11):
            for t in range(lag, 11):
                plot_rows.append({'preference': field, 'earlier_night': t-lag, 'later_night': t, 'lag': lag,
                                  'vehicles': len(ids), 'mean_abs_difference': float(np.abs(values[t]-values[t-lag]).mean())})
        interior = np.all((values > 1e-10) & (values < 1-1e-10), axis=0)
        updated = np.abs(post-old) > 1e-10
        groups = {'all': np.ones(len(ids), dtype=bool), 'private': roles == 'COMMUTER',
                  'operating': roles == 'GIG_WORKER', 'always_interior': interior,
                  'ever_changed': updated.any(axis=0)}
        result[field] = {label: dict(n=int(mask.sum()), **paired_windows(values[:,mask]))
                         for label, mask in groups.items()}
        result[field]['opened_at'] = float(values[0].mean())
        result[field]['closed_at'] = float(values[-1].mean())
        result[field]['nonzero_suggestions'] = (np.abs(change)>1e-10).sum(axis=1).tolist()
        result[field]['nonzero_applied'] = updated.sum(axis=1).tolist()
        result[field]['drivers_ever_changed'] = int(updated.any(axis=0).sum())
        if result[field]['drivers_ever_changed'] != len(ids) - evidence['trajectories'][field]['never_changed']:
            raise ValueError('Distinct drivers with an applied change differ from the evolution journal')
    return result, pd.DataFrame(plot_rows)


def purchase_prices(records):
    """Check the deterministic historical-price statistic against a previous-paid-price reference."""
    result = {}
    for arm in ARMS:
        folder = Path(records[arm]['path']).parent
        m = read_json(folder / 'run_manifest.json')
        ids = sorted(m['decision_population']['selected_vehicle_ids'])
        states = pd.read_csv(folder / 'repeated_driver_states.csv')
        before = states[states.phase.eq('opening')]
        closing = states[states.phase.eq('closing')].set_index(['day','driver']).sort_index()
        anchor = before.pivot(index='day', columns='driver', values='price_anchor').loc[DAYS,ids]
        nrg = closing.bought_kwh.unstack().loc[DAYS,ids]
        actual = closing.bought_cny.unstack().loc[DAYS,ids].div(nrg.where(nrg.gt(0)))
        lagged = actual.ffill().shift().fillna(anchor.iloc[0])
        np.testing.assert_allclose(anchor.iloc[0], 1.)
        if arm == 'daily_reset':
            np.testing.assert_allclose(anchor, 1.)
        else:
            rule = m['scientific_settings']['agent']
            rounded = actual.map(lambda x: round(x, 2))
            predicted = (rule['price_anchor_new']*rounded + rule['price_anchor_old']*anchor).where(
                nrg.gt(.01) & rounded.gt(.01), anchor)
            np.testing.assert_allclose(predicted.iloc[:-1], anchor.iloc[1:], atol=1e-10, rtol=0)
        result[arm] = {'positive_purchase_drivers': actual.count(axis=1).tolist(),
                       'anchor_mae_cny_kwh': anchor.sub(actual).abs().mean(axis=1).tolist(),
                       'previous_paid_price_mae_cny_kwh': lagged.sub(actual).abs().mean(axis=1).tolist()}
    return result


def lag_heatmap(ax, row_data):
    nights = np.arange(2,11)
    fields = [('anxiety', 2), ('anxiety', 3), ('anxiety', 4),
              ('price_sensitivity', 2), ('price_sensitivity', 3), ('price_sensitivity', 4)]
    lookup = row_data.set_index(['preference','lag','later_night']).mean_abs_difference
    matrix = np.array([[lookup.get((field,lag,t), np.nan) for t in nights] for field,lag in fields])
    expected_missing = np.array([[t < lag for t in nights] for _,lag in fields])
    np.testing.assert_array_equal(np.isnan(matrix), expected_missing)
    cmap = LinearSegmentedColormap.from_list('preference_difference', COLORS)
    cmap.set_bad('#e8e9eb')
    norm = Normalize(vmin=0, vmax=np.ceil(np.nanmax(matrix)*100)/100)
    bounds = np.arange(1.5,11.5)
    mesh = ax.pcolormesh(bounds, np.arange(7), matrix, cmap=cmap, norm=norm,
                         shading='flat', edgecolors='white', linewidth=.6)
    ax.set(xlim=(bounds[0],bounds[-1]), ylim=(6,0), xticks=nights, yticks=np.arange(6)+.5,
           xlabel='夜间反思轮次')
    ax.set_yticklabels(['续航焦虑 · 2 夜','3 夜','4 夜','价格敏感度 · 2 夜','3 夜','4 夜'])
    ax.tick_params(axis='y', length=0, pad=3)
    ax.spines['left'].set_visible(False)
    ax.axhline(3, linewidth=1.45, color='white')
    for iy, (_, lag) in enumerate(fields):
        for it, t in enumerate(nights):
            val = matrix[iy,it]
            if np.isnan(val):
                ax.text(t,iy+.5,'–',ha='center',va='center',fontsize=7,color='#727b80')
            elif lag == 4:
                ax.text(t, iy+.5, f'{val:.4f}', ha='center', va='center', fontsize=6.65,
                        color='white' if norm(val) > .58 else INK)
    cax = ax.inset_axes([.775,1.12,.215,.045])
    bar = ax.figure.colorbar(mesh,cax=cax,orientation='horizontal')
    bar.set_ticks([0,.02,.04,.06]); bar.outline.set_visible(False)
    cax.tick_params(labelsize=6.4,pad=1.1,length=1.7)
    cax.set_title('逐车平均绝对差', fontsize=7.0, pad=2)


def physical_figure(profiles):
    configure()
    mpl.rcParams.update({'font.family':['Arial', 'Microsoft YaHei', 'DejaVu Sans'],
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 76 / 25.4))
    fig.subplots_adjust(left=.082,right=.975,bottom=.32,top=.845,wspace=.21)
    cmap = LinearSegmentedColormap.from_list('battery_level',['#fdf1d9','#f5cc90','#e99761','#bc5c45','#813746'])
    arrays = [np.asarray(profiles['arms'][arm]['all']['hourly_soc_percent']) for arm in ARMS]
    norm = Normalize(vmin=np.floor(np.min(arrays)), vmax=np.ceil(np.max(arrays)))
    for ax, letter, label, values in zip(axes, 'ab', ('保留跨日经验','每日重置经验'), arrays, strict=True):
        mesh=ax.pcolormesh(np.arange(25),np.arange(.5,11),values,cmap=cmap,norm=norm,
                           shading='flat', linewidth=0, edgecolors='none')
        for y in np.arange(1.5,10):
            ax.axhline(y, lw=.45, color='white')
        ax.set(xlim=(0,24),ylim=(10.5,.5),xticks=[0,6,12,18,24],yticks=list(range(1,11)),xlabel='时刻（小时）')
        ax.text(0,1.105,letter,transform=ax.transAxes,ha='left',va='baseline',fontsize=10,weight='bold')
        ax.annotate(label,(0,1.105),xycoords='axes fraction',xytext=(12,0),textcoords='offset points',
                    annotation_clip=False,ha='left',va='baseline',fontsize=8.7,weight='bold')
    axes[0].set_ylabel('重复工作日')
    cax=fig.add_axes([.32,.115,.41,.035]); bar=fig.colorbar(mesh,cax=cax,orientation='horizontal')
    bar.set_ticks(np.arange(norm.vmin,norm.vmax+1,2)); bar.outline.set_visible(False)
    bar.set_label('车队平均荷电状态 SoC（%）', fontsize=7.3, labelpad=2)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=['a','b'], strict=True,
                                       require_panel_labels=True, tolerance_pt=1.5,
                                       json_out=ROOT/'qa'/f'{PHYSICAL}_alignment.json')
    fig.savefig(OUT/f'{PHYSICAL}.pdf'); fig.savefig(OUT/f'{PHYSICAL}.svg')
    fig.savefig(OUT/f'{PHYSICAL}.png',dpi=600)
    plt.close(fig)


def main():
    archived = source_data()
    state = read_json(OUT/'ten_workday_state_profiles.json')
    if state['protocol_sha256'] != archived['protocol_sha256'] or any(
            state['sources'][a]['manifest_sha256'] != archived['arm_manifests'][a]['sha256'] for a in ARMS):
        raise ValueError('Figures would combine different simulations')
    summary, lags = preference_results(archived)
    price = purchase_prices(archived['arm_manifests'])
    figure(archived, filename=NAME,
           panel_a=('同一驾驶员相隔多夜的偏好变化', '320 辆 · 每格比较本夜与 2、3 或 4 夜前的偏好系数 · 第 0 夜为初始值',
                    lambda ax: lag_heatmap(ax,lags)))
    physical_figure(state)
    lags.to_csv(OUT/f'{NAME}.csv',index=False,encoding='utf-8-sig')
    result = dict(seed=42,n=320,nights=DAYS, protocol_sha256=archived['protocol_sha256'],
                  sources=archived['arm_manifests'], companion_soc_data_sha256=checksum(OUT/'ten_workday_state_profiles.json'),
                  measure='Mean across all the same drivers of the absolute difference between implemented coefficients at two nights. '
                          'Night 0 is the prescribed pre-reflection state. Both coefficients are on their original 0–1 scales. '
                          'The two five-night windows consist of post-reflection states 1–5 and 6–10. Each contains the same ten '
                          'unordered distinct night pairs. The four-night comparison pairs nights 1 and 5, and 6 and 10. '
                          'The plotted lags of two, three and four nights complement the single-night changes in panel b. '
                          'Always-interior is a post-hoc sensitivity subset that never touches either parameter bound, '
                          'including the initial value. Ever-changed is a retrospective descriptive subset with at least '
                          'one implemented update over ten nights. A 1e-10 threshold handles floating-point noise. '
                          'This is a retrospective finite-horizon analysis.',
                  preferences=summary, purchase_price_diagnostic=price, nightly_preferences=archived['nightly_preferences'],
                  reflections=archived['reflections'])
    (OUT / f'{NAME}_data.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
