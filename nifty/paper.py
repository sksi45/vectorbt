"""NSE paper trial. All returns are percentages. No broker connectivity."""
from pathlib import Path
import datetime as dt
from zoneinfo import ZoneInfo
import json, os
import numpy as np
import pandas as pd
import vectorbt as vbt

out = Path("reports")
out.mkdir(exist_ok=True)
cost = .0015  # illustrative friction per side, includes slippage
horizons = [1,2,3,5,10]
def read(t):
    return pd.read_csv(Path("bars")/(t+".csv"),index_col="date",parse_dates=True)

idx = read("_index")
dates = idx.index
today = dates[-1]
day = str(today.date())
assert dates.is_unique and dates.is_monotonic_increasing
if (today-dates[0]).days < 1826:
    raise RuntimeError("Need five years of index history")
universe = pd.read_csv("bars/universe.csv",keep_default_na=False).symbol.tolist()
frames = {t:read(t).reindex(dates) for t in universe if (Path("bars")/(t+".csv")).exists()}
def field(k):
    return pd.DataFrame({t:d[k] for t,d in frames.items()},index=dates)
c,o,hi,lo,v = map(field,["close","open","high","low","volume"])
fresh = c.iloc[-1].dropna().index
missing = sorted(set(universe)-set(fresh))
if len(fresh)<.95*len(universe):
    raise ValueError("Latest session coverage below 95%")
def ma(n):
    return vbt.MA.run(c,window=n).ma.set_axis(c.columns,axis=1)
m20,m50,m200 = map(ma,[20,50,200])
rsi = vbt.RSI.run(c,window=14).rsi.set_axis(c.columns,axis=1)
def cross(a,b):
    return (a>b)&(a.shift()<=b.shift()) if hasattr(b,"shift") else (a>b)&(a.shift()<=b)
macd = c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
vol = v/v.shift().rolling(7).mean()
strength = c.pct_change(20,fill_method=None).sub(idx.close.pct_change(20),axis=0)
range20 = hi.rolling(20).max()/lo.rolling(20).min()-1
rules = {
    "Volume surge":(vol.round(2)>=1.5)&(c>c.shift()),
    "20-day breakout":c>hi.shift().rolling(20).max(),
    "RSI recovery":cross(rsi,30),
    "MACD cross":cross(macd,macd.ewm(span=9,adjust=False,min_periods=9).mean()),
    "Golden cross":cross(m50,m200),
    "52-week breakout":c>hi.shift().rolling(252).max(),
    "Trend pullback":cross(c,m20)&(m20>m50)&(m50>m200),
    "Range expansion":(range20.shift()<.08)&(c>hi.shift().rolling(10).max())&(vol>1.2),
    "Relative momentum":cross(strength,.05)&(c>m50),
    "Lower band recovery":cross(c,m20-2*c.rolling(20).std())&(rsi<45)
}
cut = today-pd.DateOffset(years=5)
stats,watch = [],[]
for name,rule in rules.items():
    events = rule & ~rule.shift(1,fill_value=False) & c.shift().notna()
    ii,jj = np.where(events.to_numpy())
    for h in horizons:
        ok = (ii+h<len(dates)) & (dates[ii]>=cut)
        i,j = ii[ok],jj[ok]
        buy = o.to_numpy()[i+1,j]
        sell = c.to_numpy()[i+h,j]
        ret = 100*(sell*(1-cost)/(buy*(1+cost))-1)
        bench = 100*(idx.close.to_numpy()[i+h]/idx.open.to_numpy()[i+1]-1)
        valid = np.isfinite(ret)&np.isfinite(bench)
        ret,bench = ret[valid],bench[valid]
        n = len(ret)
        rec = dict(strategy=name,days=h,samples=n,win_pct=100*(ret>0).mean() if n else None,
                   mean_pct=ret.mean() if n else None,median_pct=np.median(ret) if n else None,
                   index_pct=bench.mean() if n else None,excess_pp=(ret-bench).mean() if n else None,
                   p10_pct=np.percentile(ret,10) if n else None)
        stats.append(rec)
        if h==3 and n>=100:
            for t in events.columns[events.iloc[-1]]:
                watch.append(dict(symbol=t,strategy=name,**{k:rec[k] for k in
                    ("samples","win_pct","mean_pct","excess_pp","p10_pct")},volume_x=vol[t].iloc[-1]))
history=pd.DataFrame(stats)
history.to_csv(out/"strategies.csv",index=False,float_format="%.4f")
ranked=pd.DataFrame(watch,columns=["symbol","strategy","samples","win_pct","mean_pct","excess_pp","p10_pct","volume_x"])
ranked=ranked.sort_values(["excess_pp","p10_pct","symbol"],ascending=[False,False,True])
ranked.to_csv(out/"signals.csv",index=False,float_format="%.4f")
# The only source of live paper orders is a previously saved, dated shortlist.
statefile=out/"ledger.json"
state=json.loads(statefile.read_text()) if statefile.exists() else dict(cash=100000.,trades=[],pending=[],asof="",nav=[])
if state["asof"]>day:
    raise RuntimeError("Refusing to rewind portfolio")
def dateix(s):
    return dates.get_loc(pd.Timestamp(s))
def price(frame,t,i):
    p=frame.at[dates[i],t]
    if not np.isfinite(p) or p<=0:
        raise ValueError(f"Missing mark for {t} on {dates[i]}")
    return float(p)
def positions():
    return [x for x in state["trades"] if not x.get("exit_day")]
start=dateix(state["asof"])+1 if state["asof"] else len(dates)-1
for i in range(start,len(dates)):
    session=str(dates[i].date())
    for order in state["pending"]:
        if order["eligible_after"]>=session:
            continue
        t=order["symbol"]
        entry=price(o,t,i)
        qty=int(min(20000.,state["cash"])/(entry*(1+cost)))
        if qty>0 and len(positions())<5:
            state["cash"]-=entry*qty*(1+cost)
            state["trades"].append(dict(**order,entry_day=session,entry=entry,qty=qty))
    state["pending"]=[]
    for tr in positions():
        p=price(c,tr["symbol"],i)
        age=i-dateix(tr["entry_day"])+1
        tr.update(mark=p,held=age,pnl=tr["qty"]*(p*(1-cost)-tr["entry"]*(1+cost)))
        if age>=3:
            state["cash"]+=p*tr["qty"]*(1-cost)
            tr.update(exit_day=session,exit=p)
    value=state["cash"]+sum(x["mark"]*x["qty"]*(1-cost) for x in positions())
    state["nav"].append(dict(session=session,cash=state["cash"],equity=value,profit=value-100000))
if state["asof"]!=day:
    now=dt.datetime.now(ZoneInfo("Asia/Kolkata"))
    # A delayed first run cannot pretend to have entered at an opening already missed.
    eligible = now.date().isoformat() if now.time()>=dt.time(9,15) else day
    held={x["symbol"] for x in positions()}
    for row in ranked.drop_duplicates("symbol").itertuples():
        if len(held)>=5 or row.excess_pp<=0:
            break
        if row.symbol not in held and row.mean_pct>0:
            state["pending"].append(dict(symbol=row.symbol,strategy=row.strategy,signal_day=day,eligible_after=eligible))
            held.add(row.symbol)
    state["asof"]=day
statefile.write_text(json.dumps(state,indent=2,allow_nan=False))
pd.DataFrame(state["nav"]).to_csv(out/"equity.csv",index=False,float_format="%.2f")
pd.DataFrame(state["trades"],columns=["symbol","strategy","signal_day","entry_day","entry","qty","held","mark","exit_day","exit","pnl"]).to_csv(out/"trades.csv",index=False,float_format="%.2f")
pd.DataFrame(state["pending"],columns=["symbol","strategy","signal_day","eligible_after"]).to_csv(out/"pending.csv",index=False)
def table(frame):
    return frame.to_markdown(index=False,floatfmt=".2f") if len(frame) else "None"
nav=state["nav"][-1]
lines=[f"# Nifty 500 paper trial · {day}",f"Fresh closes {len(fresh)}/{len(universe)} · Virtual equity ₹{nav['equity']:,.2f} · Net P&L ₹{nav['profit']:,.2f}",
       "## Pending simulations",table(pd.read_csv(out/"pending.csv")),
       "Entry at the first session open strictly after eligible_after, recorded after that session closes. Up to five ₹20,000 allocations, whole shares, third session close exit. A rerun preserves existing orders.",
       "## Recent paper trades",table(pd.read_csv(out/"trades.csv").tail(10)),
       "## Today's highest ranked signals",table(ranked.drop_duplicates("symbol").head(10)),
       "Ranked by historical three-session mean return above the Nifty 50 in percentage points, then by the 10th percentile. Minimum 100 completed observations per rule. Pending orders require positive average and excess returns.",
       "## Five-year historical results · three trading sessions",table(history[history.days==3].sort_values("excess_pp",ascending=False)),
       f"Signal window from {cut.date()} to {day}. New matches only. Enter next open and exit at the specified session close. Modelled cost 0.15% per side. Index comparison uses the same dates before costs. Full horizons in strategies.csv.",
       "Independent historical observations may overlap. Today's constituents introduce survivorship bias. Prices use Yahoo daily bars without dividend adjustment. Results are in-sample and do not predict future returns. Paper orders only.",
       "Missing current prices: "+(", ".join(missing) or "none")]
report="\n\n".join(lines)+"\n"
(out/"README.md").write_text(report)
(out/(day+".md")).write_text(report)
with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as stream:
    stream.write(report)
print(report[:1300])
