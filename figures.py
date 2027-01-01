import shutil
from settings import OUT,ROOT
from tug_core import ANOMALIES, MICRO, POOLS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter,PercentFormatter
from cjk_plot_helper import configure_cjk_font,save_figure_verified
import numpy as np
import pandas as pd

INK = "#172F46"
COLORS = ["#176298","#D15A33","#118776","#8762A6","#A8811A","#AB3868","#498037","#293F55"]
LABELS = ["隔夜","日内","闭到闭"]


def read(name):
    df = pd.read_csv(OUT/f"{name}.csv")
    df = df[df.pool==POOLS[0]]
    if "weight" in df:
        df = df[df.weight=="VW"]
    if "mode" in df:
        df = df[df["mode"]=="OPEN"]
    return df


def canvas(title,sub,rows=1,cols=2,**kwargs):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.edgecolor":"#C6D0D8","legend.frameon":False,"axes.titlepad":12})
    prop = configure_cjk_font()
    fig,axes = plt.subplots(rows,cols,figsize=(16,9),dpi=150,**kwargs)
    fig.subplots_adjust(left=.10,right=.96,bottom=.14,top=.80,wspace=.26,hspace=.42)
    fig.text(.055,.935,title,fontsize=22,weight="bold")
    fig.text(.055,.875,sub,fontsize=12,color="#43637B")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE6EB",lw=.75)
        ax.margins(x=.025)
    return fig,axes,prop


def finish(fig,prop,name,sync):
    path = OUT/"images"/(name+".png")
    save_figure_verified(fig,path,prop,dpi=300)
    plt.close(fig)
    if sync:
        folder = ROOT/"docs"/"images"
        folder.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,folder/path.name)


def legend(fig,ax,ncol,y=.037):
    lines,labels = ax.get_legend_handles_labels()
    assert len(set(labels))==len(labels)
    fig.legend(lines,labels,loc="lower center",bbox_to_anchor=(.5,y),ncol=ncol,fontsize=10)


def years(ax,step=2):
    lo,hi = ax.get_xlim()
    first,last = mdates.num2date(lo).year+1,mdates.num2date(hi).year
    ax.set_xticks([pd.Timestamp(y,1,1) for y in range(first,last+1,step)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def panorama(sync):
    fig,axes,prop = canvas("01    隔夜与日内收益的分化", "剔除微盘股的主池   /   流通市值加权   /   开盘价分界   /   右图为 2017–2026 年 D10 减 D1 月收益的 Newey–West t 值",
                           2,2,gridspec_kw={"width_ratios":[1.12,1]})
    market,lags = read("market_monthly"),read("lags")
    for i,start in enumerate([2010,2017]):
        ax = axes[i,0]
        g = market[market.month>=str(start)]
        t = pd.to_datetime(g.month)+pd.offsets.MonthEnd()
        for j,k in enumerate(["night","day","cc"]):
            ax.plot([t.iloc[0]-pd.offsets.MonthEnd(),*t],np.r_[1,(1+g[k]).cumprod()],
                    label=LABELS[j],color=COLORS[j],lw=2)
        ax.set_yscale("log")
        ax.set_yticks([.03,.1,.3,1,3,10,30,100] if i==0 else [.2,.5,1,2,5,10])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
        ax.set_title(f"{start}–2026   |   复利净值（对数轴）",loc="left")
        years(ax,3 if i==0 else 2)
        ax = axes[i,1]
        for j,dst in enumerate(["night","day"]):
            s = lags[(lags.source==["night","day"][i])&(lags.target==dst)]
            ax.plot(np.arange(len(s)),s.t,"o-",color=COLORS[j],lw=2,ms=5)
        ax.set_xticks(range(len(s)),s.lag.astype(int))
        ax.axhspan(-1.96,1.96,color="#E6ECF0")
        ax.axhline(0,color=INK,lw=.7)
        ax.set_title(f"按{LABELS[i]}收益排序   |   横轴为滞后月数",loc="left")
    legend(fig,axes[0,0],3)
    fig.text(.74,.058,"灰带为 ±1.96",fontsize=10)
    finish(fig,prop,"fig1_overnight_vs_intraday_nav",sync)


def bars(ax,table,labels):
    y = np.arange(len(labels))
    for j,col in enumerate(["night","day"]):
        ax.barh(y+(j-.5)*.34,table[col],height=.31,color=COLORS[j],label=LABELS[j])
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(False)
    ax.grid(axis="x",color="#DFE6EB")
    ax.axvline(0,color=INK,lw=.9)


def anomalies(sync):
    fig,axes,prop = canvas("02    十二项异象的隔夜与日内贡献","月均 CAPM Alpha（%）   /   A 股主池流通市值加权   /   美股取自 Lou、Polk 与 Skouras（2019）表 2，仅列可比方向")
    fig.subplots_adjust(left=.12,wspace=.35)
    data = read("anomalies")
    for ax,key,title in zip(axes,["capm","us_capm"],["A 股   |   2017–2026","美股   |   1993–2013"]):
        df = data.pivot(index="factor",columns="target",values=key).reindex(ANOMALIES)*100
        bars(ax,df,ANOMALIES)
        for j,v in enumerate(df.night):
            if pd.isna(v):
                ax.text(.06,j,"无对应项",color="#748B9A",va="center",fontsize=9)
        ax.set_title(title,loc="left")
        ax.set_xlim(-4.5,4.5)
    legend(fig,axes[0],2)
    finish(fig,prop,"fig2_anomalies_tug_of_war",sync)


def strategies(sync):
    fig,axes,prop = canvas("03    微观资金流与组合表现","主池   /   左图为月度同期回归，流通市值加权   /   右图为按当期权益调整仓位的 T+1 扣费撮合，D10 采用流通市值加权",
                           2,2,gridspec_kw={"width_ratios":[.82,1.45]})
    fig.subplots_adjust(left=.13,bottom=.18,wspace=.26)
    spec = axes[0,0].get_gridspec()
    for ax in axes[:,0]:
        ax.remove()
    ax = fig.add_subplot(spec[:,0])
    ax.set_axisbelow(True)
    df = read("fm")
    coefs = df[df.method=="WLS"].pivot(index="factor",columns="target",values="mean").reindex(MICRO.keys())
    bars(ax,coefs,["早盘大单","尾盘大单","全天大单","全天小单","早盘主动","尾盘主动","下跌时间重心","日内基调",
                   "日内 SEM","买单撤单","卖单撤单","二阶段买单","二阶段大买单"])
    ax.set_title("收益变动 1 个百分点对应的标准差变化",loc="left",fontsize=12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v/100:.2f}"))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.065),ncol=2)
    daily = pd.read_csv(OUT/f"{POOLS[0]}_daily.csv",index_col="date")
    daily.index = pd.to_datetime(daily.index.astype(str))
    nav = (1+daily).cumprod()
    names = ["VW_Bench","STR_CC","STR_NIGHT_REV","STR_DAY_REV","TUG_LINEAR","TUG_PLUS_HF",
             "DAILY10_BASE","DAILY10_PLUS_TUG_HF"]
    labels = ["同池基准","整月反转","隔夜反转","日内反转","隔夜与日内","分解加高频","日频十项","日频加分解与高频"]
    for i,name in enumerate(names):
        s = nav[name+("_net" if i==0 else "_VW_net")]
        for j,y in enumerate([s,s/nav.VW_Bench_net-1]):
            axes[j,1].plot(y.index,y,color=COLORS[i],label=labels[i],lw=1.65 if i in (0,7) else 1.15,
                           linestyle="--" if i==0 else "-")
    axes[1,1].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for a,title in zip(axes[:,1],["扣费复利净值","累计超额（相对同池扣费基准）"]):
        years(a)
        a.set_title(title,loc="left")
    h,l = axes[0,1].get_legend_handles_labels()
    assert len(l)==len(set(l))==8
    fig.legend(h,l,loc="lower center",bbox_to_anchor=(.69,.025),ncol=4,fontsize=9,columnspacing=1.2)
    finish(fig,prop,"fig3_microstructure_and_backtest",sync)


def charts(sync):
    panorama(sync)
    anomalies(sync)
    strategies(sync)
