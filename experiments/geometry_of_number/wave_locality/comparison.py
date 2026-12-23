"""Emit an offline, interactive view of the paired probe archive on stdout."""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_locality"
LABELS = {
    "live":"Living rule", "relax":"Simple recovery", "ekf":"Joint filter",
    "rational":"Rational rule", "tangent":"Matched rational", "shared":"Uniform recovery",
    "open":"Force only", "open_match":"Same rule, no sensors", "zero":"Predict no difference",
    "frozen":"Fixed springs", "elastic":"Instant elasticity", "uniform":"Average the links",
    "swapped":"Swap sides", "erased":"Erase link changes", "uniform_early":"Average at release",
    "stop_at_release":"Freeze at release", "stop_at_probe":"Freeze at tap",
    "scaled":"Rescaled living", "scaled_rational":"Rescaled rational",
}


def contrast(y):
    h = (y[...,0,:]-y[...,1,:])/.16
    return h[:,:,0]-h[:,:,1]


def typical(x):
    return (1000*np.median(np.sqrt((x*x).mean(-1)),axis=0)).round(6).tolist()


def data():
    summary = json.loads((OUT/"summary.json").read_bytes())["final"]
    with np.load(OUT/"base_targets.npz") as f:
        target, rest = contrast(f["free"]), contrast(f["rest"])
    signals = dict(source=typical(target), rest=typical(rest))
    losses = {}
    for name in LABELS:
        with np.load(OUT/f"base_forecast_{name}.npz") as f:
            forecast = contrast(f["y"])
        signals[name] = typical(forecast)
        losses[name] = [summary["means"][name][key] for key in ("side","gap10","gap40","gap120",
                       "difference_shared","difference_instant")]
    return dict(labels=LABELS, signals=signals, losses=losses, count=len(target))


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Where the first push still matters</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,light-dark(#172a35,#e7eef4));--soft:color-mix(in srgb,var(--ink) 76%,var(--background,Canvas));--rule:var(--border,light-dark(#d3dce2,#41505d));--live:color-mix(in srgb,var(--chart-1,light-dark(#096dd6,#83baff)) 78%,var(--ink));--rival:color-mix(in srgb,var(--chart-2,light-dark(#a4511c,#fac17f)) 72%,var(--ink))}
*{box-sizing:border-box}
body{margin:0 auto;max-width:820px;color:var(--ink);font:13px/1.48 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
h2{font-size:15px;font-weight:630;margin:0}p{color:var(--soft);margin:5px 0 8px;font-size:12px}
.flex{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:5px 12px}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:5px 9px}
select{color:var(--ink);font-family:inherit;font-size:12px;border:1px solid var(--rule);background:var(--background,Canvas);border-radius:6px;padding:4px;min-height:29px;max-width:100%;cursor:pointer}
select:focus-visible{outline:2px solid var(--ring,var(--live));outline-offset:2px}
figure{margin:0}figcaption{font-size:12px;line-height:1.45;color:var(--soft);margin-top:7px}
.legend{display:flex;flex-wrap:wrap;gap:3px 14px;font-size:12px;margin:8px 0}
.legend span:before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:currentColor}
.live{color:var(--live);font-weight:650}.rival{color:var(--rival);font-weight:580}
svg{display:block;width:100%;height:178px;font-family:inherit;overflow:visible}
.sep{border-top:1px solid var(--rule);margin:15px 0 12px}
.row{display:grid;grid-template-columns:150px 1fr 55px;gap:8px;align-items:center;min-height:24px;font-size:12.5px}
.row b{text-align:right;font-weight:540}
.bar{height:9px;background:color-mix(in srgb,currentColor 50%,transparent);border-radius:2px}
.live .bar,.rival .bar{background:currentColor}
@media(max-width:455px){.row{grid-template-columns:128px 1fr 48px;gap:6px;font-size:12px}.controls{gap:5px}h2{font-size:14px}.legend{gap:3px 9px}}
</style></head>
<body>
<div class="flex"><h2>Effect of moving the first push</h2>
<div class="controls"><select id="material" aria-label="Material">
<option value="0">Local recovery</option><option value="1">Uniform recovery</option><option value="2">No memory</option></select>
<select id="comparison" aria-label="Compare the living rule with"></select></div></div>
<p>The tap stays in place. Only the side of the earlier push changes.</p>
<figure><div class="legend"><span>Actual</span><span class="live">Living rule</span><span class="rival" id="other"></span></div>
<svg id="gaps" role="img"></svg>
<figcaption id="effect"></figcaption></figure>
<div class="sep"></div>
<div class="flex"><h2>Forecast error</h2><div class="controls">
<select id="view" aria-label="Forecast comparison"><option value="models">Predictors</option><option value="changes">Interventions</option><option value="scale">Scale checks</option></select>
<select id="period" aria-label="Scoring condition"><option value="0">Local · All gaps</option><option value="1">Short gap</option><option value="2">Middle gap</option><option value="3">Long gap</option><option value="4">Local vs uniform</option><option value="5">Local vs no memory</option></select>
</div></div>
<p id="measure"></p>
<div id="bars" aria-live="polite"></div><p id="scope"></p>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const views={models:['ekf','relax','rational','live','open','shared','frozen','elastic','zero'],
changes:['live','open_match','stop_at_release','stop_at_probe','uniform','uniform_early','swapped','erased','tangent'],
scale:['live','scaled','rational','scaled_rational','relax','ekf']};
el('comparison').add(new Option('Stop residual motion','rest'));
for (const [k,v] of Object.entries(data.labels)) if(k!=='live' && k!=='zero')el('comparison').add(new Option(v,k));
el('comparison').value='ekf';
function plot(){
 const c=el('comparison').value, m=Number(el('material').value);
 const cols=['source','live',c], colors=['var(--ink)','var(--live)','var(--rival)'];
 const name=c==='rest'?'Actual after stopping motion':data.labels[c];
 const sig=cols.map(k=>data.signals[k][m]);
 const peak=Math.max(.1,...sig.flat());
 const top=peak<2?Math.ceil(peak*2)/2:Math.ceil(peak);
 const width=Math.max(275,el('gaps').clientWidth), w=(width-32)/3;
 const spacing=Math.min(37,w*.31), bw=Math.min(23,spacing*.62), y=v=>145-118*v/top;
 el('other').textContent=name;
 let shapes='',alt=[];
 for (const v of [0,top/2,top]){
  shapes+='<path d="M26 '+y(v)+'H'+width+'" fill="none" stroke="var(--rule)"/><text x="21" y="'+(y(v)+4)+'" fill="var(--soft)" font-size="11" text-anchor="end">'+v+'</text>';
 }
 ['Short · 1','Middle · 4','Long · 12'].forEach((gap,j)=>{
  const x=28+(j+.5)*w;
  shapes+='<text x="'+x+'" y="166" font-size="12" text-anchor="middle" fill="var(--ink)">'+gap+'</text>';
  const labels=['Actual','Living rule',name];
  sig.forEach((series,i)=>{
   const v=series[j], mid=x+(i-1)*spacing;
   const info=gap+' · '+labels[i]+' '+v.toFixed(3);
   alt.push(info);
   shapes+='<rect x="'+(mid-bw/2)+'" y="'+y(v)+'" width="'+bw+'" height="'+(145-y(v))+'" rx="2" fill="'+colors[i]+'"><title>'+info+'</title></rect>';
   shapes+='<text x="'+mid+'" y="'+(y(v)-6)+'" text-anchor="middle" fill="'+colors[i]+'" font-size="'+(w<120?10:11)+'">'+v.toFixed(w<119?1:2)+'</text>';
  });
 });
 el('gaps').innerHTML=shapes;
 el('gaps').setAttribute('aria-label',alt.join('. '));
 el('effect').textContent='Gap length in simulation time. Bars show the median size of the near–far difference in tap response (RMS × 1,000) on '+data.count+' simulated devices. '+(c==='rest'?'Stopping motion keeps the condition of each spring intact.':'Choose “Stop residual motion” to isolate spring memory on copies of the device.');
}
function chart(){
 const i=Number(el('period').value), view=el('view').value, c=el('comparison').value;
 el('measure').textContent=i<4?'Lower is better. The local score counts errors in timing, size and direction.':'Can the forecast tell materials apart under the same push? A force-only model predicts no change. Lower is better.';
 const keys=views[view].slice().sort((a,b)=>data.losses[a][i]-data.losses[b][i]);
 const max=data.losses[keys[keys.length-1]][i];
 el('bars').innerHTML=keys.map(k=>'<div class="row '+(k==='live'?'live':k===c?'rival':'')+'"><span>'+data.labels[k]+'</span><div class="bar" style="width:'+(data.losses[k][i]/max*100)+'%"></div><b>'+data.losses[k][i].toFixed(3)+'</b></div>').join('');
 el('scope').textContent='Mean normalized squared error across devices. '+(view==='scale'?'The scale checks are exploratory.':i>3?'This score uses the difference between the two materials across all gaps. Only the living rule had formal discrimination tests.':i?'Individual gaps are descriptive.':'The registered score pools all three gaps within each device.');
}
el('material').onchange=plot;el('comparison').onchange=()=>{plot();chart()};
el('period').onchange=chart;el('view').onchange=chart;
window.addEventListener('resize',plot);plot();chart();
</script>
</body></html>"""


if __name__ == "__main__":
    sys.stdout.write(HTML.replace("__DATA__",json.dumps(data(),allow_nan=False,separators=(",",":")))+"\n")
