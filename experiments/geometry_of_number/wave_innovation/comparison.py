"""Self-contained visual comparison built from the sealed held-out scores."""
import json
from pathlib import Path
from statistics import median
import sys

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_innovation"
LABELS = {
    "guided":"Guided springs", "matched_strain":"Matched stretch only",
    "strain":"Tuned stretch only", "scalar":"One shared signal",
    "tangent":"Slope-matched rule", "simple":"Simple gated springs",
    "bank":"Direct estimator", "zero":"Predict zero"
}
PANELS = {
    "side":"Local response", "difference_shared":"Local vs uniform",
    "difference_instant":"Local vs instant", "gap120":"Local after a long wait"
}


def data():
    summary = json.loads((OUT/"summary.json").read_bytes())["final"]
    rows = json.loads((OUT/"base_scores.json").read_bytes())["arms"]
    timing = json.loads((OUT/"base_timing.json").read_bytes())
    return dict(n=summary["n"],labels=LABELS,panels=PANELS,
                values={k:[summary["means"][a][k] for a in LABELS] for k in PANELS},
                medians={k:[median(rows[a][k]) for a in LABELS] for k in PANELS},
                timing={k:{name:row[name] for name in ("mean_gate","mean_write_opportunity")}
                        for k,row in timing.items()})


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reading a spring’s response to a second push</title>
<style>
:root{color-scheme:light dark;--text:var(--foreground,CanvasText);--paper:var(--background,Canvas);
--quiet:color-mix(in srgb,var(--text) 74%,var(--paper));
--line:var(--border,color-mix(in srgb,var(--text) 15%,var(--paper)));
--main:color-mix(in srgb,var(--chart-1,light-dark(#006dc3,#74b7fe)) 82%,var(--text));
--filter:color-mix(in srgb,var(--chart-2,light-dark(#188251,#50c49a)) 80%,var(--text));
--other:color-mix(in srgb,var(--text) 43%,var(--paper));
--warn:color-mix(in srgb,var(--chart-3,light-dark(#a66409,#f2ae4b)) 82%,var(--text))}
*{box-sizing:border-box}
body{margin:0 auto;max-width:860px;line-height:1.45;color:var(--text);font:13px/1.45 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
.heading{display:flex;align-items:center;justify-content:space-between;gap:7px;flex-wrap:wrap}
.stat{display:inline-flex;gap:4px}
.stat button{padding:4px 10px;font-size:12px;min-height:26px}
h2{font-size:15px;letter-spacing:-.02em;font-weight:640;margin:0}
p{margin:4px 0;color:var(--quiet);font-size:12px}
.controls{display:flex;gap:5px;flex-wrap:wrap;margin:12px 0 10px}
button{border:1px solid var(--line);border-radius:var(--radius,7px);font:inherit;font-weight:520;font-size:12px;padding:6px 10px;background:transparent;color:var(--quiet);cursor:pointer;line-height:1.35}
button:hover{border-color:var(--main)}
button:focus-visible{outline:2px solid var(--main);outline-offset:1px}
button[aria-pressed=true]{color:var(--text);background:color-mix(in srgb,var(--main) 11%,transparent);border-color:var(--main)}
.list{display:grid;gap:3px;min-height:208px}
.row{display:grid;grid-template-columns:180px 1fr 52px;align-items:center;gap:8px;min-height:23px;line-height:1.15;font-size:12px}
.track{background:color-mix(in srgb,var(--text) 6%,transparent);height:10px;border-radius:2px}
.bar{height:10px;background:var(--other);border-radius:2px}
.value{text-align:right}
.key{font-weight:650;color:var(--text)}
.key .bar{background:var(--main)}
.direct{font-weight:600}.direct .bar{background:var(--filter)}
#scale{font-size:11px;color:var(--quiet);text-align:right;margin:4px 0 0}
.detail{border-top:1px solid var(--line);margin-top:13px;padding-top:13px}
.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:7px 0 3px;font-size:12px}
.legend span{display:flex;align-items:center;gap:5px}
.swatch{display:inline-block;border-top:3px solid;width:16px}
.plot{width:100%;height:136px;display:block;overflow:visible}
svg text{fill:var(--quiet);font-size:11px}
@media(max-width:525px){.row{grid-template-columns:130px 1fr 42px;gap:7px;min-height:29px}.controls{display:grid;grid-template-columns:1fr 1fr}button{padding:6px 3px;min-height:34px}.legend{gap:9px}}
</style>
</head>
<body>
<section aria-label="Held-out forecasts">
<div class="heading"><h2>Forecast error at the hidden sensor</h2><div class="stat" role="group" aria-label="Summary statistic"><button id="mean" aria-pressed="true">Mean</button><button id="median" aria-pressed="false">Median</button></div></div>
<p id="subtitle"></p>
<div class="controls" id="tabs" role="group" aria-label="Choose a forecast to compare"></div>
<div id="scores" class="list" aria-live="polite"></div>
<div id="scale"></div>
</section>
<section class="detail" aria-label="Observation timing">
<h2>When did the signal allow a spring to soften?</h2>
<p>A high signal lets the pushed spring soften more while stretched. Lines show averages for each material.</p>
<div class="legend"><span><i class="swatch" style="border-color:var(--main)"></i>Local memory</span><span><i class="swatch" style="border-color:var(--warn);border-top-style:dashed"></i>Uniform</span><span><i class="swatch" style="border-color:var(--filter);border-top-style:dotted"></i>Instant</span></div>
<svg class="plot" id="traces" role="img" aria-label="Mean signal by material over the duration of the first push"></svg>
<p id="caption"></p>
</section>
<script>
const d=__DATA__, $=id=>document.getElementById(id);
let stat='values',panel='difference_shared';
for (const label of ['mean','median']) $(label).onclick=()=>{stat=label==='mean'?'values':'medians';render(panel);};
function render(k){
 panel=k;
 $('mean').setAttribute('aria-pressed',String(stat==='values'));
 $('median').setAttribute('aria-pressed',String(stat==='medians'));
 $('subtitle').textContent=(stat==='values'?'Preregistered mean':'Descriptive median')+' of normalized squared errors on '+d.n+' devices. Shorter bars are better.';
 for (const button of $('tabs').children) button.setAttribute('aria-pressed',String(button.dataset.k===k));
 const values=d[stat][k],limit=Math.ceil(10*Math.max(...values))/10;
 $('scores').replaceChildren();
 Object.entries(d.labels).forEach(([id,label],i)=>{
  const el=document.createElement('div');el.className='row'+(id==='guided'?' key':id==='bank'?' direct':'');
  const value=values[i],width=100*value/limit;
  el.innerHTML='<span>'+label+'</span><div class="track"><div class="bar" style="width:'+width+'%"></div></div><span class="value">'+value.toFixed(3)+'</span>';
  el.title=label+' • '+value.toPrecision(6);$('scores').appendChild(el);
 });
 $('scale').textContent='Bar scale 0 to '+limit.toFixed(1)+' · '+d.panels[k];
}
for (const [k,v] of Object.entries(d.panels)){
 const b=document.createElement('button');b.type='button';b.textContent=v;b.dataset.k=k;
 b.onclick=()=>render(k);$('tabs').appendChild(b);
}
render(panel);
function plot(){
 const svg=$('traces'),width=svg.clientWidth||520,left=33,right=width-15;
 const X=t=>left+(right-left)*t/120,Y=y=>108-96*y;
 let draw='';
 for(const y of [0,.5,1]){
  draw+='<line x1="'+left+'" y1="'+Y(y)+'" x2="'+right+'" y2="'+Y(y)+'" stroke="var(--line)"/><text x="25" y="'+(Y(y)+4)+'" text-anchor="end">'+y+'</text>';
 }
 for(const t of [0,30,60,90,120]){
  draw+='<text x="'+X(t)+'" y="128" text-anchor="middle">'+(t/10)+'</text>';
 }
 for (const [name,col,style] of [['local','main',''],['shared','warn','6 4'],['instant','filter','1 4']]){
  const path=d.timing[name].mean_gate.map((v,i)=>(i?'L':'M')+X(i)+' '+Y(v)).join(' ');
  draw+='<path fill="none" d="'+path+'" stroke="var(--'+col+')" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="'+style+'"/>';
 }
 svg.innerHTML=draw;
}
plot();new ResizeObserver(plot).observe($('traces'));
const early=d.timing.local.mean_write_opportunity.slice(0,60).reduce((a,b)=>a+b,0);
$('caption').textContent='Time since the first push began, in simulation units. On the local material, '+Math.round(100*early)+'% of the opportunity to soften had passed by the midpoint, based on how far the spring stretched.';
</script>
</body>
</html>"""


if __name__=="__main__":
    sys.stdout.write(HTML.replace("__DATA__",json.dumps(data(),allow_nan=False,separators=(",",":"))))
