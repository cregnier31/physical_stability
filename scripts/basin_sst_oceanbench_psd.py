#!/usr/bin/env python3
"""Native SST PSD using the same OceanBench estimator as SSH."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from basin_ssh_oceanbench_psd import REGIONS, MODELS, geometry, spectrum_rows, forecast_store, open_cloudferro, ENDPOINT
from basin_ssh_oceanbench_members import plot
from gloens_member_ssh_psd import LAT_CANDIDATES,LON_CANDIDATES,MEMBER_CANDIDATES,TIME_CANDIDATES

def pick(names,candidates):
    for k in candidates:
        if k in names: return k
    raise ValueError(f"Missing {candidates}; available: {list(names)}")

def surface(ds,lead,raw,model):
    name=pick(ds.data_vars,("tos","sst","sosstsst","sea_surface_temperature","thetao","votemper","temperature","theta","CT"))
    da=ds[name]
    t=pick(da.dims,TIME_CANDIDATES)
    da=da.isel({t:lead})
    lat=ds[pick(ds.variables,LAT_CANDIDATES)]
    lon=ds[pick(ds.variables,LON_CANDIDATES)]
    if lat.ndim==lon.ndim==1:
        dims=(lat.dims[0],lon.dims[0])
        lo,la=np.meshgrid(lon.values,lat.values)
    elif lat.ndim==lon.ndim==2 and lat.dims==lon.dims:
        dims=lat.dims;la,lo=lat.values,lon.values
    else: raise ValueError("Unsupported geographic coordinates")
    md=pick(da.dims,MEMBER_CANDIDATES) if raw else None
    for d in list(da.dims):
        if d in dims or d==md: continue
        if d.lower() not in ("depth","deptht","deptho","z","lev","depthu","depthv"):
            raise ValueError(f"Unexpected SST dimension {d}")
        print("Surface level",d,da[d].values[0],flush=True)
        da=da.isel({d:0})
    units=str(da.attrs.get("units","")).lower().replace(" ","").replace("_","")
    if not units and model in ("GLONET","GLOW","GLO12") and name=="thetao":
        values=np.asarray(da.values)
        valid=values[np.isfinite(values)]
        if not valid.size or np.min(valid)<-5 or np.max(valid)>50 or np.percentile(valid,95)<5:
            raise ValueError(f"Missing {model} units: values not consistent with Celsius SST")
        print(f"{model} thetao missing units: assuming Celsius; finite range",float(valid.min()),float(valid.max()),flush=True)
        units="celsius"
    if units in ("k","kelvin","degk","degreeskelvin"): offset=273.15
    elif units in ("c","degc","celsius","degreecelsius","degreescelsius","degreec","degreesc","°c"): offset=0.
    else: raise ValueError(f"Unrecognized temperature units {units!r} for {name}")
    print("SST",name,"units",units,"dims",da.dims,flush=True)
    return da,md,dims,la,lo,offset

def compute(a):
    mean_dir=a.output_dir/"mean";member_dir=a.output_dir/"members"
    for d in (mean_dir,member_dir): d.mkdir(parents=True,exist_ok=True)
    for date in pd.date_range(a.start,a.end,freq="7D"):
        init=date.strftime("%Y%m%d");filename=f"{init}_lead01.csv"
        if all((d/filename).exists() for d in (mean_dir,member_dir)): continue
        gi=(date+timedelta(days=1)).strftime("%Y%m%d")
        ge=(date+timedelta(days=28)).strftime("%Y%m%d")
        try:
            means=[];members=[]
            def record(v,geo,model,target,label=None):
                for k,(rows,dx) in geo.items():
                    f,p,n,d=spectrum_rows(v,rows,dx)
                    if not np.isfinite(p).all(): raise ValueError("Nonfinite PSD")
                    for x,y in zip(f,p):
                        item=dict(init=init,lead=1,region=k,model=model,frequency_cpkm=x,psd=y,n_segments=n,dx_km=d)
                        if label is not None: item["member_label"]=label
                        target.append(item)
            with ExitStack() as stack:
                for model in MODELS:
                    raw=model=="GLOENS"
                    store=a.gloens_store_template.format(init=gi,end=ge) if raw else forecast_store(model,init)
                    ds=stack.enter_context(open_cloudferro(store,endpoint=a.endpoint,anonymous=True))
                    da,md,dims,la,lo,offset=surface(ds,0 if raw else 1,raw,model)
                    geo={k:geometry(la,lo,b) for k,b in REGIONS.items()}
                    if not raw:
                        record(da.transpose(*dims).values-offset,geo,model,means)
                    else:
                        if da.sizes[md]!=50: raise ValueError("Expected 50 members")
                        labels=np.asarray(da[md].values).astype(str)
                        if len(set(labels))!=50: raise ValueError("Duplicate member labels")
                        total=np.zeros(la.shape,dtype=np.float64)
                        for i,label in enumerate(labels):
                            v=da.isel({md:i}).transpose(*dims).values.astype(np.float64)-offset
                            total+=v
                            record(v,geo,model,members,label)
                            print(init,model,i+1,"/ 50",flush=True)
                        record(total/50,geo,model,means)
            for d,records in ((mean_dir,means),(member_dir,members)):
                out=d/filename;tmp=out.with_suffix(".tmp")
                pd.DataFrame(records).to_csv(tmp,index=False);tmp.replace(out)
            print(init,"finished",flush=True)
        except Exception as exc:
            print(init,"FAILED",repr(exc),flush=True)
            with (a.output_dir/"failures.log").open("a") as log: print(init,repr(exc),file=log)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("compute")
    c.add_argument("--start",default="2024-01-03")
    c.add_argument("--end",default="2024-12-25")
    c.add_argument("--endpoint",default=ENDPOINT)
    c.add_argument("--gloens-store-template",default="MOISICEEF/glo4-ens50_ng_1d-m_{init}-{end}_2DT-oce_fcst_R{init}.zarr")
    c.add_argument("--output-dir",type=Path,required=True)
    q=sub.add_parser("plot")
    q.add_argument("--input-dir",type=Path,required=True)
    q.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="compute": compute(a)
    else:
        a.member_dir=a.input_dir/"members";a.mean_dir=a.input_dir/"mean";a.variable="SST"
        plot(a)
if __name__=="__main__": main()
