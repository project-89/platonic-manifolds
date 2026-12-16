"""Render the sealed M3D-12 predictions and direct fixed-length checks without refitting."""

import gzip
import json

from .adapter import digest, require
from .native_run import check, encode
from .tension_run import OUT

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which part of a bend transfers?</title>
<style>
:root{--ink:var(--foreground,CanvasText);--quiet:color-mix(in srgb,var(--ink) 75%,transparent);
--line:var(--border,#cfd3db);--blue:var(--chart-1,#1b67b4);--gold:var(--chart-3,#ae6914);
--green:var(--chart-2,#0a876a)}
body{margin:0;color:var(--ink);font:14px/1.45 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
h1,h2,h3{margin:0 0 6px;font-size:17px;letter-spacing:-.018em}h2,h3{margin-top:16px}
h3{font-size:15px}p{margin:6px 0}small,footer,label,.key{font-size:12px;color:var(--quiet)}
.controls,.key,.numbers{display:flex;gap:8px 14px;margin:10px 0 6px;flex-wrap:wrap}
label{flex:1;min-width:105px}select{width:100%;display:block;padding:5px 4px;margin-top:3px;color:var(--ink);
background:var(--popover,Canvas);font:inherit;font-size:14px;border:1px solid var(--line);border-radius:6px}
.key b{font-size:15px}svg{display:block;width:100%;height:214px}svg text{font-size:11px;fill:var(--ink)}
.numbers{gap:8px}.numbers div{flex:1;border-top:1px solid var(--line);padding:7px 0}
.numbers b{display:block;font-size:17px}button{border:1px solid var(--line);background:transparent;
color:inherit;cursor:pointer;font-size:13px;padding:6px;border-radius:6px}
button[aria-pressed="true"]{border-color:var(--blue);background:color-mix(in srgb,var(--blue) 12%,transparent)}
#buttons{display:flex;gap:6px}#buttons button{flex:1}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);text-align:right;padding:5px 2px}
td:first-child,th:first-child{text-align:left}
footer{overflow-wrap:anywhere;margin-top:12px}
@media(max-width:450px){td,th{font-size:12px}.controls,.key{gap:5px 10px}
.numbers b{font-size:15px}select{font-size:13px}.numbers small{font-size:11px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We asked whether keeping each molecule’s own tension would improve the prediction of a sideways push. It helped on average, but the improvement varied by molecule. The strongest compression exposed a gap in the reference set. We should test whether adding examples with greater bending resistance closes that gap.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-12 · PRELIMINARY / EXPLORATORY · 4 new ions · 16 structures · 25 references</small>
<div class="controls"><label>Test molecule<select id="species">
<option value="N3">N₃⁻</option><option value="OCN">OCN⁻</option>
<option value="NO2" selected>NO₂⁺</option><option value="HCO">HCO⁺</option></select></label>
<label>Electronic calculation<select id="level">
<option value="large">6-31+G(d,p) · primary</option><option value="small">6-31G · check</option>
</select></label></div>
<h3>Will a sideways push meet resistance?</h3>
<small>Positive stiffness restores the straight line. Negative stiffness pushes the middle atom farther from it. Units are Hartree/bohr².</small>
<div class="key"><span><b style="color:var(--blue)">●</b> Calculated</span>
<span><b style="color:var(--gold)">■</b> Whole response</span>
<span><b style="color:var(--green)">▲</b> Local tension kept</span></div>
<svg id="plot" role="img" aria-label="Measured and predicted sideways stiffness at each length"></svg>
<div id="buttons" role="group" aria-label="Select both lengths as a percentage of their design values"></div>
<small>Choose both bond lengths as a fraction of their design values. Lines connect distinct calculations.</small>
<div id="details" aria-live="polite">
<div class="numbers"><div><small>Local tension</small><b id="t"></b></div>
<div><small>Bend resistance</small><b id="b"></b></div><div><small>Net stiffness</small><b id="k"></b></div></div>
<p id="detail"></p><small id="check"></small><p id="limit"></p>
</div>
<h3>Did retaining tension improve the forecast?</h3>
<table><thead><tr><th>Group</th><th>Whole</th><th>Split</th><th>Signs correct</th></tr></thead><tbody id="groups"></tbody></table>
<small>Root mean squared error. Lower is better. The last column shows correct signs before and after retaining local tension.</small>
<h3>How much did settling contribute?</h3>
<table><thead><tr><th>Reader with local tension</th><th>Error</th><th>Signs correct</th></tr></thead><tbody id="controls"></tbody></table>
<small>Same reference pool throughout. The reference mean transfers average bend resistance without choosing neighbors.</small>
<footer id="footer"></footer>
<script>
const data=@@DATA@@, ids=['N3','OCN','NO2','HCO'], ions=['N₃⁻','OCN⁻','NO₂⁺','HCO⁺'], lengths=[90,96,100,108];
const el=id=>document.getElementById(id), fmt=v=>(v>=0?'+':'−')+Math.abs(v).toFixed(4);
const raw='response/live/raw', split='response/live/split';
let selected=0;
function line(x,y,u,v,style=''){return '<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="var(--line)" '+style+'/>'}
function text(x,y,t,a='middle'){return '<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+t+'</text>'}
function plot(d,idx){
  const svg=el('plot'),w=svg.clientWidth, x=i=>51+(w-76)*(lengths[i]-90)/18;
  const rows=[d.pred[raw],d.pred[split],d.truth].map(a=>a.slice(idx,idx+4));
  const vals=rows.flat(), lo=Math.min(0,...vals), hi=Math.max(0,...vals);
  const step=Math.max(.025,Math.ceil((hi-lo)/.10)*.025);
  const bottom=Math.floor(lo/step)*step,top=Math.ceil(hi/step)*step;
  const y=v=>12+(top-v)/(top-bottom)*172;
  let z='<rect x="'+(x(selected)-15)+'" y="4" width="30" height="190" fill="var(--ink)" opacity=".06"/>';
  for(let a=bottom;a<top+.0001;a+=step){
    z+=line(42,y(a),w-6,y(a),Math.abs(a)<1e-8?'style="stroke:var(--ink)"':'')+
       text(36,y(a)+4,Math.abs(a)<1e-8?'0':a.toFixed(3),'end');
  }
  lengths.forEach((v,i)=>z+=text(x(i),208,v+'%'));
  rows.forEach((row,j)=>{
    const color=['var(--gold)','var(--green)','var(--blue)'][j];
    z+='<polyline fill="none" stroke="'+color+'" stroke-width="2" '+(j===0?'stroke-dasharray="5 4"':'')+' points="'+row.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    row.forEach((v,i)=>{z+='<g transform="translate('+x(i)+' '+y(v)+')" fill="'+color+'">'+
      ['<rect x="-3.5" y="-3.5" width="7" height="7"/>','<path d="M0 -5L4.5 4H-4.5Z"/>','<circle r="3.9"/>'][j]+'</g>'});
  });
  svg.innerHTML=z;
}
function add(body,list){const r=el(body).insertRow();list.forEach(v=>r.insertCell().textContent=v)}
function update(){
  const level=el('level').value,d=data[level], id=el('species').value, idx=4*ids.indexOf(id), n=idx+selected;
  plot(d,idx);
  Array.from(el('buttons').children).forEach((b,i)=>b.setAttribute('aria-pressed',selected===i));
  const t=d.pred.tension[n], k=d.truth[n];
  el('t').textContent=fmt(t);el('b').textContent=fmt(k-t);el('k').textContent=fmt(k);
  el('detail').textContent='At '+lengths[selected]+'% the original vote gives '+fmt(d.pred[raw][n])+
    '. Keeping local tension gives '+fmt(d.pred[split][n])+'. The neighbors contribute '+fmt(d.pred[split][n]-t)+' of bend resistance.';
  el('check').textContent=level==='large'?'Directly bending at fixed bond lengths gives '+fmt(data.fixed[n])+'.':'Fixed-length validation used the larger basis only.';
  const upper=d.bounds.split.upper[n],lower=d.bounds.split.lower[n];
  el('limit').textContent='Any split vote must lie between '+fmt(lower)+' and '+fmt(upper)+'. '+
    (k>upper||k<lower?'The measured value is outside that interval.':'This bound does not rule out the measured value.');
  el('groups').replaceChildren();el('controls').replaceChildren();
  ids.concat('all').forEach((key,i)=>{
    const total=i===4,a=total?d.overall:d.groups[key], m=a[raw], s=a[split];
    add('groups',[total?'All':ions[i],m.rmse.toFixed(4),s.rmse.toFixed(4),m.correct+' → '+s.correct+' of '+(total?16:4)]);
  });
  for(const [label,key] of [['Adaptive links',split],['Direct similarity','response/direct/split'],
      ['Fixed links','response/fixed/split'],['Shuffled links','response/shuffled/split'],
      ['Snapshot · adaptive','static/live/split'],['Reference mean','mean/split'],['Tension only','tension']]){
    const a=d.overall[key];add('controls',[label,a.rmse.toFixed(4),a.correct+' of 16']);
  }
  el('footer').textContent='Primary verdicts · Tension split '+data.large.split+' · Settling '+data.large.settling+
    '. Restricted Hartree–Fock. This tests a prescribed displacement at a fixed structure. Manifest SHA-256 @@HASH@@';
}
lengths.forEach((v,i)=>{let b=document.createElement('button');b.textContent=v+'%';b.onclick=()=>{selected=i;update()};el('buttons').append(b)});
el('level').onchange=el('species').onchange=update;window.addEventListener('resize',update);update();
</script></body></html>
"""


def render():
    check(OUT)
    summary = json.loads((OUT/"summary.json").read_bytes())
    forecasts = json.loads(gzip.decompress((OUT/"forecasts.json.gz").read_bytes()))["data"]["predictions"]
    data = {k: dict(**summary[k], pred=forecasts[k]["pred"]) for k in ("small", "large")}
    data["fixed"] = [r["b"] for r in summary["checks"]["fixed"]]
    return PAGE.replace("@@DATA@@", encode(data).decode().strip()).replace(
        "@@HASH@@", digest(OUT/"receipts.sha256")).encode()


if __name__ == "__main__":
    page = render()
    path = OUT / "comparison.html"
    if path.exists():
        require(page == path.read_bytes(), "Comparison changed")
    else:
        with path.open("xb") as f:
            f.write(page)
