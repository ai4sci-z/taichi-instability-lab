#!/usr/bin/env python3
"""Render density, pressure, speed and vorticity from RT and KH field archives."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

CASES={
    "rt": {"threshold": 10., "crop": (.08, .32, .23, .52)},
    "kh": {"threshold": 5., "crop": (1.7, 2.4, .42, .84)},
}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
                     "axes.labelsize":12,"axes.titlesize":13,
                     "xtick.labelsize":10,"ytick.labelsize":10})


def load(path, time):
    with np.load(path, allow_pickle=False) as d:
        data={k:d[k] for k in ["density","pressure","velocity_x","velocity_y","x","y"]}
        time_key = next((key for key in ("simulation_time", "simulated_time", "time") if key in d), None)
        if time is None and time_key is None:
            raise ValueError(f"{path.name} does not record simulation time. Supply the time explicitly.")
        data["time"] = time if time is not None else float(d[time_key].item())
    x,y=data["x"],data["y"]
    dx,dy=float(x[1]-x[0]),float(y[1]-y[0])
    assert np.allclose(np.diff(x),dx) and np.allclose(np.diff(y),dy)
    data["speed"]=np.hypot(data["velocity_x"],data["velocity_y"])
    # Discard one cell on every boundary: no extrapolated or assumed ghost values.
    data["vorticity"]=(data["velocity_y"][2:,1:-1]-data["velocity_y"][:-2,1:-1])/(2*dx)-(data["velocity_x"][1:-1,2:]-data["velocity_x"][1:-1,:-2])/(2*dy)
    data["extent"]=(float(x[0]-dx/2),float(x[-1]+dx/2),float(y[0]-dy/2),float(y[-1]+dy/2))
    data["vorticity_extent"]=(float(x[0]+dx/2),float(x[-1]-dx/2),float(y[0]+dy/2),float(y[-1]-dy/2))
    data["dx"],data["dy"]=dx,dy
    return data


def save(fig, name, output_dir):
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fields_plot(key,case,data,output_dir):
    if key=="rt":
        fig,axes=plt.subplots(1,4,figsize=(11.6,7.5),layout="constrained")
    else:
        fig,axes=plt.subplots(4,1,figsize=(10.5,14.4),layout="constrained")
    specs=[("density",r"(a) Density $\rho$","viridis"),
           ("pressure",r"(b) Pressure $p$","magma"),
           ("speed",r"(c) Speed $|\mathbf{u}|$","cividis"),
           ("vorticity",r"(d) Vorticity $\omega_z$","RdBu_r")]
    for ax,(field,label,cmap) in zip(axes,specs):
        a=data[field];extent=data["extent"]
        kw={}
        if field=="vorticity":
            vmax=float(np.max(np.abs(a)))
            kw["norm"]=SymLogNorm(linthresh=case["threshold"],linscale=1,base=10,vmin=-vmax,vmax=vmax)
            extent=data["vorticity_extent"]
        im=ax.imshow(a.T,origin="lower",extent=extent,aspect="equal",interpolation="nearest",cmap=cmap,**kw)
        ax.set_title(label);ax.set_xlabel("x");ax.set_ylabel("y")
        if key=="rt":
            cb=fig.colorbar(im,ax=ax,orientation="horizontal",pad=.035,shrink=.98)
        else:
            cb=fig.colorbar(im,ax=ax,pad=.025,shrink=.9)
        cb.ax.tick_params(labelsize=10)
        if field=="vorticity":
            ticks=[-100,-10,0,10,100] if key=="rt" else [-100,-10,-5,0,5,10,100]
            cb.set_ticks(ticks)
            cb.set_ticklabels([str(v) for v in ticks])
    grid = f"{data['x'].size} x {data['y'].size}"
    fig.suptitle(f"{key.upper()} {grid}, t = {data['time']:.7f}",fontsize=15)
    save(fig,f"cfd-{key}-multifield",output_dir)


def zoom_plot(fields, output_dir):
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.2),layout="constrained")
    for ax,(key,data) in zip(axes,fields.items()):
        case=CASES[key];xmin,xmax,ymin,ymax=case["crop"]
        ix=np.flatnonzero((data["x"]>=xmin)&(data["x"]<=xmax))
        iy=np.flatnonzero((data["y"]>=ymin)&(data["y"]<=ymax))
        a=data["density"][ix[0]:ix[-1]+1,iy[0]:iy[-1]+1]
        extent=(data["x"][ix[0]]-data["dx"]/2,data["x"][ix[-1]]+data["dx"]/2,
                data["y"][iy[0]]-data["dy"]/2,data["y"][iy[-1]]+data["dy"]/2)
        im=ax.imshow(a.T,origin="lower",extent=extent,cmap="viridis",interpolation="nearest",aspect="equal")
        ax.set_title(f"{key.upper()}: vortex-core detail\nt = {data['time']:.7f}")
        ax.set_xlabel("x");ax.set_ylabel("y")
        fig.colorbar(im,ax=ax,pad=.03,shrink=.86,label=r"Local density $\rho$")
    save(fig,"cfd-vortex-details",output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in CASES:
        parser.add_argument(f"--{key}", type=Path, required=True)
        parser.add_argument(f"--{key}-time", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    all_fields = {key: load(getattr(args, key), getattr(args, f"{key}_time")) for key in CASES}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics={}
    for key,data in all_fields.items():
        case=CASES[key]
        fields_plot(key,case,data,args.output_dir)
        metrics[key]={"source":getattr(args, key).name,"time":data["time"],"dx":data["dx"],"dy":data["dy"],
            "vorticity_definition":"dv/dx - du/dy; centered differences; remove one outer cell on all four sides",
            "vorticity_color_scale":{"kind":"symmetric_log","linthresh":case["threshold"],"clipped":False},
            "fields":{k:{"min":float(data[k].min()),"max":float(data[k].max()),
                         "abs_p99":float(np.percentile(np.abs(data[k]),99))}
                      for k in ["density","pressure","speed","vorticity"]},
            "zoom_bounds":list(case["crop"])}
    zoom_plot(all_fields, args.output_dir)
    (args.output_dir / "cfd-multifield-metrics.json").write_text(
        json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
