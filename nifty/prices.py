"""Download daily bars and verify the actual NSE session before analysis."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime as dt
import io, re, time
from zoneinfo import ZoneInfo
from urllib.parse import quote
import pandas as pd
import numpy as np
import requests

IST = ZoneInfo("Asia/Kolkata")
now = dt.datetime.now(IST)
target = now.date() - dt.timedelta(days=int(now.hour < 16))
while target.weekday() >= 5:
    target -= dt.timedelta(days=1)
folder = Path("bars")
folder.mkdir(exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0 (compatible; NSE-paper-research/1.0)"}

def constituents():
    for host in ("nsearchives.nseindia.com", "www.niftyindices.com", "niftyindices.com"):
        try:
            url = "https://" + host + "/content/indices/ind_nifty500list.csv"
            res = requests.get(url, timeout=12, headers=headers)
            res.raise_for_status()
            df = pd.read_csv(io.BytesIO(res.content))
            syms = sorted(set(df.Symbol.str.strip()))
            assert 490 <= len(syms) <= 510 and all(re.fullmatch(r"[A-Z0-9&.\-]+", t) for t in syms)
            print("Constituents", url, len(syms), flush=True)
            return syms, dict(zip(df.Symbol.str.strip(),df.Series.str.strip())) if 'Series' in df else dict.fromkeys(syms,'EQ')
        except Exception as e:
            print("List error", host, str(e)[:150], flush=True)
    raise RuntimeError("No validated Nifty 500 list")

def official(target=target):
    import zipfile
    prefix = "https://nsearchives.nseindia.com/"
    for zipped in [True,False]:
        try:
            url = prefix + (f"content/cm/BhavCopy_NSE_CM_0_0_0_{target:%Y%m%d}_F_0000.csv.zip" if zipped else f"products/content/sec_bhavdata_full_{target:%d%m%Y}.csv")
            resp=requests.get(url,headers=headers,timeout=20)
            resp.raise_for_status()
            if zipped:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    data=pd.read_csv(z.open(z.namelist()[0]),low_memory=False)
                fields=["TckrSymb","SctySrs","TradDt","OpnPric","HghPric","LwPric","ClsPric","TtlTradgVol"]
            else:
                data=pd.read_csv(io.BytesIO(resp.content),skipinitialspace=True,low_memory=False)
                fields=["SYMBOL","SERIES","DATE1","OPEN_PRICE","HIGH_PRICE","LOW_PRICE","CLOSE_PRICE","TTL_TRD_QNTY"]
            data=data[fields].copy()
            data.columns=["symbol","series","date","open","high","low","close","volume"]
            data.date=pd.to_datetime(data.date.str.strip(),format="mixed").dt.date
            data.symbol=data.symbol.str.strip()
            data=data[(data.date==target)&data.symbol.isin(series)].copy()
            data.series=data.series.str.strip()
            data=data[(data.series==data.symbol.map(series))|data.series.isin(["RR","IV","SM","BE","EQ"])]
            data["preferred"]=data.series==data.symbol.map(series)
            data=data.sort_values("preferred").drop_duplicates("symbol",keep="last").drop(columns=["series","preferred"])
            assert len(data)>450
            print("NSE daily file",url,len(data),flush=True)
            return data.set_index("symbol").to_dict("index")
        except Exception as e:
            print("NSE file error",str(e)[:160],flush=True)
    return {}

def get(t):
    file = folder / (t + ".csv")
    if file.exists() and pd.read_csv(file).date.iloc[-1] == str(target):
        return True
    sym = "^NSEI" if t == "_index" else t + ".NS"
    for i in range(2):
        try:
            time.sleep(.12 + i)
            res = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/" + quote(sym,safe=""),
                params={"range":"10y","interval":"1d","events":"div,splits"},headers=headers,timeout=12)
            if res.status_code == 429:
                raise RuntimeError("Provider rate limit")
            res.raise_for_status()
            obj = res.json()["chart"]["result"][0]
            meta = obj["meta"]
            assert meta["currency"] == "INR" and meta["symbol"].upper() == sym
            d = pd.DataFrame(obj["indicators"]["quote"][0])
            d["date"] = pd.to_datetime(obj["timestamp"],unit="s",utc=True).tz_convert(IST).date
            d = d[d.date <= target].drop_duplicates("date",keep="last").sort_values("date").copy()
            if d.empty:
                raise ValueError("No bars")
            stamp = dt.datetime.fromtimestamp(meta["regularMarketTime"], IST)
            ix = d.index[-1]
            if pd.isna(d.at[ix,"close"]) and stamp.date()==d.at[ix,"date"] and stamp.hour*60+stamp.minute>=930:
                d.at[ix,"close"] = meta["regularMarketPrice"]
            if t in daily:
                d=pd.concat([d[d.date<target],pd.DataFrame([daily[t]])],ignore_index=True)
            if t=="_index":
                d["volume"]=1
            d = d[(d.low>0)&(d.volume>0)&(d.open>=d.low)&(d.high>=d.open)&(d.close>=d.low)&(d.close<=d.high)]
            if len(d)<2:
                raise ValueError("Insufficient history")
            d.tail(1550).to_csv(file,index=False,columns=["date","open","high","low","close","volume"])
            if d.date.iloc[-1] == target:
                return True
            err = "Latest valid date "+str(d.date.iloc[-1])
        except Exception as e:
            err = str(e)[:150]
    print("Unavailable",t,err,flush=True)
    return False

if __name__ == "__main__":
    print("Target",target,flush=True)
    syms, series = constituents()
    daily=official()
    if not get("_index"):
        raise RuntimeError("No Nifty 50 close for requested session (holiday or delayed feed)")
    pd.Series(syms,name="symbol").to_csv(folder/"universe.csv",index=False)
    with ThreadPoolExecutor(6) as pool:
        good = list(pool.map(get,syms))
    # A newly listed member may lack Yahoo history. Recover a bounded window
    # from the exchange. Leave longer lookbacks unavailable until sufficient data.
    absent = {t:[daily[t]] for t,ok in zip(syms,good) if not ok and t in daily}
    if 0<len(absent)<=8:
        print("Using short NSE history",sorted(absent),flush=True)
        sessions = pd.read_csv(folder/"_index.csv").date.iloc[-23:-1].tolist()
        for date in reversed(sessions):
            time.sleep(.4)
            old=official(dt.date.fromisoformat(date))
            for t in absent:
                if t in old:
                    absent[t].append(old[t])
            if not old:
                break
        for t,rows in absent.items():
            bars=pd.DataFrame(rows).sort_values("date")
            if len(bars)>=10 and (bars.volume>0).all() and (bars.low>0).all() and bars.close.between(bars.low,bars.high).all() and bars.open.between(bars.low,bars.high).all():
                bars.to_csv(folder/(t+".csv"),index=False)
                good[syms.index(t)]=True
    print("Fresh",sum(good),"/",len(syms),flush=True)
    if sum(good) < .95*len(syms):
        raise RuntimeError("Insufficient coverage")
