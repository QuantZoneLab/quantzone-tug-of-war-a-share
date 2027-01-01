from settings import OUT
from tug_core import ridge,nw,save_json
from demo_data import market
import numpy as np
import pandas as pd


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cjk_plot_helper import configure_cjk_font,save_figure_verified
    data = market()
    x = data[["night","day"]].to_numpy()[:-1]
    y = data.cc.to_numpy()[1:]
    rows = []
    for year in range(2017,2027):
        start = data.index.get_loc(f"{year}-01")-1
        cut = start-24
        b,a,grid,_,i = ridge((x[:cut],y[:cut]),(x[cut:start],y[cut:start]))
        pred = x[start:start+12]@b+a
        rows.extend(zip(data.index[start+1:start+13],pred,y[start:start+12],[grid[i]]*12))
    test = pd.DataFrame(rows,columns=["month","prediction","actual","alpha"])
    assert len(test)==120 and np.isfinite(test.prediction).all()
    test.to_csv(OUT/"demo_prediction.csv",index=False)
    nav = (1+data).cumprod()
    metrics = {k:dict(zip(["mean","t"],nw(data[k]))) for k in data}
    metrics["mse"] = np.mean((test.prediction-test.actual)**2)
    save_json(OUT/"demo_metrics.json",metrics)
    prop = configure_cjk_font()
    fig,ax = plt.subplots(figsize=(10,5))
    for c,label in zip(data,["隔夜","日内","闭到闭"]):
        ax.plot(pd.to_datetime(nav.index),nav[c],label=label)
    ax.set_yscale("log")
    ax.set_yticks([.03,.1,.3,1,3,10,30,100],labels=["0.03","0.1","0.3","1","3","10","30","100"])
    ax.minorticks_off()
    ax.set_xticks([pd.Timestamp(t,1,1) for t in range(2010,2027,3)])
    ax.set_title("主池月度复利净值   /   流通市值加权")
    ax.legend(ncol=3,loc="upper left")
    save_figure_verified(fig,OUT/"demo.png",prop,dpi=150)
    plt.close(fig)
    print("市场月数",len(data),"样本外月数",len(test),"MSE",metrics["mse"])
