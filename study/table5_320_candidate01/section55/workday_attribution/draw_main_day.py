"""Camera-ready figure for the single main workday used in Section 5.5."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from capture import HERE, read


FOLDER = HERE / 'main_day_42'
BLUE, GREEN, INK, GRAY = '#006eab', '#18755f', '#172f3c', '#506773'


def figure():
    scores = read(FOLDER/'station_choices.json')
    plans = read(FOLDER/'native_first_offers.json')
    if scores['seeds'] != [42] or sum(map(sum, plans['counts'])) != plans['vehicles']:
        raise ValueError('Use the main-day paired data only')
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'], 'font.size':9,
                         'axes.edgecolor':'#8f9da4', 'axes.labelcolor':INK, 'text.color':INK,
                         'xtick.color':GRAY,'ytick.color':GRAY,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig = plt.figure(figsize=(9.45, 3.85), facecolor='white')
    spec = fig.add_gridspec(1, 2, width_ratios=(1.9, 1), left=.073, right=.976, bottom=.213, top=.755, wspace=.31)
    ax = fig.add_subplot(spec[0,0])
    coordinates = [[0,1,2], [3.65,4.65,5.65]]
    labels = []
    for premium, group in enumerate(coordinates):
        cells = [scores['by_price_time'][f'{premium}/{i}'] for i in range(3)]
        for field, color, marker, offset, ls in [('q_fast',BLUE,'o',-.055,'-'), ('mnl_fast',GREEN,'s',.055,'--')]:
            xs, ys = [], []
            for x, cell in zip(group,cells):
                if not cell['events']:
                    continue
                pos = x+offset
                xs.append(pos)
                ys.append(100*cell['mean'][field])
                if 'ci95' in cell:
                    low, high = (100*v for v in cell['ci95'][field])
                    ax.vlines(pos,low,high,color=color,lw=1.0,alpha=.7)
                    ax.hlines([low,high],pos-.06,pos+.06,color=color,lw=1.0,alpha=.7)
            ax.plot(xs,ys,color=color,marker=marker,ls=ls,ms=5.6,lw=1.45,mec='white',mew=.65,zorder=3)
        ax.text(group[1],106.5,'价差 ≤0.10 元/kWh' if premium==0 else '价差 >0.10 元/kWh',
                ha='center',va='bottom',fontsize=8.1,color=GRAY)
        labels.extend(f'{a}\n{c["events"]} 次' for a,c in zip(('<5','5–<15','≥15'), cells))
    ax.axvline(2.83,color='#c6d1d5',ls=':',lw=1)
    ax.set_xticks(sum(coordinates,[]),labels)
    ax.set_xlim(-.40,6.04); ax.set_ylim(-4,116); ax.set_yticks([0,25,50,75,100])
    ax.grid(axis='y',lw=.7,color='#dfe6e9'); ax.set_axisbelow(True)
    ax.set_ylabel('选择最快可开始充电的站点（%）')
    ax.set_xlabel('相对最低价站节省的行驶及排队时间（分钟）',labelpad=5)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3,pad=3)
    fig.text(.073,.942,'(a)  快充站的时间与电价权衡',fontsize=11.2,fontweight='bold',va='center')
    handles=[Line2D([],[],color=BLUE,marker='o',ms=5.5,lw=1.4,label='System 2（Qwen）'),
             Line2D([],[],color=GREEN,marker='s',ms=5.5,ls='--',lw=1.4,label='SC-MNL')]
    ax.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,1.075),ncol=2,frameon=False,
              fontsize=8,handlelength=2,borderaxespad=0,columnspacing=1.4)

    mat = fig.add_subplot(spec[0,1]); counts=plans['counts']
    colors = LinearSegmentedColormap.from_list('native_offers', ['#edf3f4','#99c2c9'])
    largest = max(map(max,counts))
    for y,row in enumerate(counts):
        for x,value in enumerate(row):
            mat.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=colors(value/largest),edgecolor='white',lw=2))
            mat.text(x,y,f'{value} 辆',ha='center',va='center',color=INK,fontsize=12,fontweight='bold')
    mat.set(xlim=(-.5,1.5),ylim=(1.5,-.5),aspect='equal')
    mat.set_xticks([0,1],['立即找站','接受延期']); mat.set_yticks([0,1],['立即找站','接受延期'])
    mat.set_xlabel('提供逐站预测时的建议',labelpad=6); mat.set_ylabel('隐去逐站预测时的建议',labelpad=5)
    mat.tick_params(length=0,pad=4); mat.spines[:].set_visible(False)
    mat.set_title(f'每车首次可延期补能，共 {plans["vehicles"]} 辆',fontsize=8.6,color=GRAY,loc='center',pad=8)
    fig.text(spec[0,1].get_position(fig).x0,.942,'(b)  同一辆车的充电时点选择',fontsize=11.2,fontweight='bold',va='center')
    fig.text(.51,.024,'(a) 误差线为按车辆重采样的 95% 区间。(b) 每辆车在同一时刻收到同一份稍后充电计划。',
             ha='center',color=GRAY,fontsize=8)
    for ext in ('png','pdf'):
        fig.savefig(FOLDER/f'Figure_6.{ext}',dpi=205 if ext=='png' else 300,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    figure()
