"""Write a standalone, browser-local view of the locked wave archive to stdout."""
import json
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parents[3] / "results/geometry_of_number/living_wave"
LABELS = {
    "live": "Living CLR", "cut": "Freeze at release",
    "rational": "Simpler adaptive", "kalman": "Linear Kalman", "frozen": "Always fixed",
    "elastic": "Instant elasticity", "mean_path": "Mean strength only",
    "shuffle": "Reassigned links", "uniform": "Flatten at release",
    "tangent": "Matched local rule", "reset": "Erase and freeze",
}


def read_data():
    summary = json.loads((OUT/"summary.json").read_bytes())
    rows = json.loads((OUT/"raw.json").read_bytes())
    with np.load(OUT/"traces.npz") as raw, np.load(OUT/"forecasts.npz") as archive:
        np.testing.assert_array_equal(archive["cut"], archive["stop"])
        traces = {k: np.round(archive[k],6).tolist() for k in LABELS}
        traces["truth"] = np.round(raw["truth"],6).tolist()
    return dict(labels=LABELS, stats=summary["arms"], traces=traces,
                strong=[r["amplitude"] == .48 for r in rows],
                sites=[r["site"] for r in rows], seeds=[r["seed"] for r in rows])


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hidden motion after release</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,light-dark(#1a2432,#e5edf9));--dim:color-mix(in srgb,var(--ink) 78%,var(--background,Canvas));--line:var(--border,light-dark(#d3dce7,#3b4755));--live:var(--chart-1,light-dark(#1261c8,#7dc4ff));--rival:var(--chart-2,light-dark(#ad541e,#fcb572))}
*{box-sizing:border-box}
body{margin:0 auto;max-width:810px;color:var(--ink);font:14px/1.43 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
h2{font-size:15px;margin:0;font-weight:620}p,figcaption{color:var(--dim);font-size:12px;margin:3px 0 9px}
.flex{display:flex;gap:5px 12px;justify-content:space-between;align-items:center;flex-wrap:wrap}
.controls{display:flex;gap:6px;align-items:center}
select,button{color:var(--ink);background:var(--background,Canvas);border:1px solid var(--line);border-radius:6px;font:inherit;font-size:12px;padding:4px 6px;cursor:pointer;min-height:28px}
.row{display:grid;align-items:center;grid-template-columns:146px 1fr 58px;gap:10px;min-height:26px;font-size:13px}
.row b{text-align:right;font-weight:520}.bar{height:10px;border-radius:3px;background:color-mix(in srgb,var(--dim) 59%,transparent)}
.live{color:var(--live);font-weight:630}.rival{color:var(--rival)}.live .bar{background:var(--live)}.rival .bar{background:var(--rival)}
.line{margin:15px 0 12px;border-top:1px solid var(--line)}figure{margin:9px 0 0}svg{display:block;width:100%;height:173px;overflow:visible}
#seek{width:100%;accent-color:var(--live);cursor:pointer;margin:0}#info,#key{font-size:12px}
#key{display:flex;gap:11px;flex-wrap:wrap;margin:9px 0 0}#key span:before{content:"";display:inline-block;vertical-align:middle;width:16px;border-top:2px solid;margin-right:5px}
#key span:last-child:before{border-top-style:dashed}#cmp{color:var(--rival);font-weight:550}
@media(max-width:450px){.row{grid-template-columns:123px 1fr 48px;gap:5px;font-size:12px}.bar{height:9px}.flex{gap:5px 8px}}
</style>
</head>
<body>
<div class="flex"><h2>Mean forecast error</h2><div class="controls">
<select id="set" aria-label="Comparison group"><option value="core">Predictors</option><option value="ablate">Controls</option></select>
<select id="strength" aria-label="Pulse strength"><option value="mean">All pulses</option><option value="weak">Weaker</option><option value="strong">Stronger</option></select></div></div>
<p id="scope"></p>
<div id="bars"></div>
<p>Lower is better. Both ways of choosing the settings for freezing at release gave identical forecasts. Only the comparison with predicting zero cleared the statistical test. Pulse subsets are descriptive.</p>
<div class="line"></div>
<div class="flex"><h2>Hidden sensor during silence</h2><label class="controls">Compare <select id="arm" aria-label="Rival forecast"></select></label></div>
<div id="key"><span>Target</span><span class="live">Living CLR</span><span id="cmp"></span></div>
<figure><svg id="wave" role="img" aria-label="Hidden displacement over six time units after release"></svg>
<div class="flex"><span id="info"></span><div class="controls"><button id="prev" aria-label="Previous trial">←</button><button id="next" aria-label="Next trial">→</button></div></div>
<input id="seek" type="range" min="0" value="0" step="1" aria-label="Trial in seed order">
<figcaption>Each simulated ring has a different pulse. The trace shows displacement over time after release. Vertical scale varies by trial.</figcaption></figure>
<script>
const data = __DATA__;
const el = id=>document.getElementById(id);
const core=['live','cut','frozen','rational','kalman','elastic'];
const extra=['live','cut','mean_path','uniform','shuffle','tangent','reset'];
let indices=[];
function chart(){
 const group=el('set').value==='core'?core:extra, key=el('strength').value;
 indices=data.strong.map((v,i)=>i).filter(i=>key==='mean'||(key==='strong')===data.strong[i]);
 el('seek').max=indices.length-1;
 el('scope').textContent=indices.length+' simulated trials · Normalized squared error · Predicting zero scores '+data.stats.zero[key].toFixed(3);
 const high=Math.max(...group.map(k=>data.stats[k][key]));
 el('bars').innerHTML=group.slice().sort((a,b)=>data.stats[a][key]-data.stats[b][key]).map(k=>
 '<div class="row '+(k==='live'?'live':k===el('arm').value?'rival':'')+'"><span>'+data.labels[k]+'</span><div class="bar" style="width:'+
 (data.stats[k][key]/high*100)+'%"></div><b>'+data.stats[k][key].toFixed(4)+'</b></div>').join('');
 trace()
}
function trace(){
 const j=Number(el('seek').value),i=indices[j], arm=el('arm').value;
 const w=Math.max(260,el('wave').clientWidth), h=173;
 const keys=['truth','live',arm];
 const range=Math.ceil(100*Math.max(...keys.flatMap(k=>data.traces[k][i]).map(Math.abs)))/100;
 const x=t=>46+(w-62)*t/6, y=v=>77-61*v/range;
 let draw='';
 for (const a of [-1,0,1]){
   const yy=y(a*range);
   draw+='<path stroke="var(--line)" d="M46 '+yy+' H'+x(6)+'"/><text text-anchor="end" font-size="11" fill="var(--dim)" x="39" y="'+(yy+4)+'">'+(a===0?'0':(a*range).toFixed(2))+'</text>';
 }
 for(let t=0;t<=6;t++)
   draw+='<text fill="var(--dim)" x="'+x(t)+'" y="158" font-size="11" text-anchor="middle">'+t+'</text>';
 ['var(--ink)','var(--live)','var(--rival)'].forEach((color,m)=>{
   const pts=data.traces[keys[m]][i].map((v,k)=> x((k+1)/10)+','+y(v)).join(' ');
   draw+='<polyline fill="none" stroke="'+color+'" stroke-linejoin="round" stroke-width="'+(m===0?2.5:2)+'" stroke-dasharray="'+(m===2?'5 3':'none')+'" points="'+pts+'"/>';
 });
 el('wave').innerHTML=draw;
 el('cmp').textContent=data.labels[arm];
 el('info').textContent='Trial '+(j+1)+' of '+indices.length+' · '+(data.strong[i]?'Stronger':'Weaker')+' · Site '+data.sites[i]+' · Seed '+data.seeds[i];
}
for (const key of Object.keys(data.labels)){
 if(key==='live')continue;
 el('arm').add(new Option(data.labels[key],key));
}
el('arm').value='elastic';
el('arm').onchange=chart;
el('strength').onchange=()=>{el('seek').value=0;chart()};
el('set').onchange=chart;el('seek').oninput=trace;
for(const [button,delta] of [['prev',-1],['next',1]]){
 el(button).onclick=()=>{el('seek').value=(Number(el('seek').value)+indices.length+delta)%indices.length;trace()};
}
window.addEventListener('resize',trace);
chart();
</script></body></html>"""


if __name__ == "__main__":
    sys.stdout.write(HTML.replace("__DATA__", json.dumps(read_data(), separators=(",",":"),
                                                       allow_nan=False))+"\n")
