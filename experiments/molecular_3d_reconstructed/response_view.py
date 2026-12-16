"""Rebuild the local interactive force comparison from the unmodified receipts."""

import json

from .adapter import digest, require
from .native_run import check, encode
from .response_sign import FOLDER, OUT

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stretching and bending in a molecular atlas</title>
<style>
:root{--ink:var(--foreground,CanvasText);--quiet:color-mix(in srgb,var(--ink) 76%,transparent);
--line:var(--border,#cacdd3);--a:var(--chart-1,#1176ba);--b:var(--chart-3,#c46221);--c:var(--chart-2,#007f67)}
body{margin:0;color:var(--ink);font:14px/1.45 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
h1,h2,h3{font-size:17px;letter-spacing:-.018em;margin:0 0 6px}h2,h3{margin-top:16px}
h3{font-size:15px}p{margin:4px 0 9px}small,footer,label,.key{font-size:12px;color:var(--quiet)}
.inputs,.key{display:flex;flex-wrap:wrap;gap:7px 15px;margin:12px 0 6px}
label{flex:1}select{display:block;width:100%;padding:6px;margin-top:3px;font-size:14px;
background:var(--popover,Canvas);color:var(--ink);border:1px solid var(--line);border-radius:6px}
svg{display:block;width:100%;overflow:visible}svg text{fill:var(--ink);font-family:inherit;font-size:11px}
#plot{height:220px}#probe{height:99px}.key b{padding-right:4px}.breakdown{display:flex;gap:6px}
.breakdown div{flex:1;padding:7px 0;border-top:1px solid var(--line)}
.breakdown b{font-size:17px;display:block}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:right;padding:5px 0;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left}
footer{margin:12px 0 0;overflow-wrap:anywhere}
@media(max-width:440px){.breakdown b{font-size:15px}.breakdown small{font-size:11px}
.key{gap:5px 10px}select{font-size:13px}th,td{font-size:12px}label{min-width:125px}}
</style></head>
<body>
<h1>Story Emerging from the Data</h1>
<p>We asked whether stretching a molecule helps predict how it bends. Extra stretch measurements
did little for the average prediction. The map missed cases where compression encouraged a bend.
Letting each molecule keep its own tension helped, even for simpler methods. That suggests testing
the same correction on fresh molecules.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-11 · PRELIMINARY / EXPLORATORY · Primary test returned an honest null</small>
<div class="inputs">
<label>Molecule<select id="species"><option value="CO2">CO₂</option><option value="N2O">N₂O</option>
<option value="HCN" selected>HCN</option><option value="HNC">HNC</option><option value="FHF">FHF⁻</option></select></label>
<label>Both bond lengths<select id="scale"><option value="92">8% shorter</option><option value="96">4% shorter</option>
<option value="100">Design lengths</option><option value="104">4% longer</option><option value="108">8% longer</option></select></label>
</div>
<svg id="probe" role="img" aria-label="Input stretches and held-out sideways bend, with force direction"></svg>
<small>Displacements exaggerated. The arrow shows the calculated force response to an upward nudge of the middle atom relative to the ends.</small>
<h3>What determines the direction of the force?</h3>
<div class="breakdown"><div><small>Existing tension</small><b id="t"></b></div>
<div><small>Fixed-length bend</small><b id="bend"></b></div><div><small>Net stiffness</small><b id="net"></b></div></div>
<p id="detail" aria-live="polite"></p>
<small>Hartree/bohr². The fixed-length contribution is inferred by subtracting tension.
Positive stiffness pushes back toward straight. Negative stiffness favors further bending along this displacement.</small>
<h3>How closely did the neighbors predict the response?</h3>
<div class="key"><span><b style="color:var(--a)">●</b>Calculated</span>
<span><b style="color:var(--b)">■</b>Original map</span>
<span><b style="color:var(--c)">▲</b>Local tension restored</span></div>
<svg id="plot" role="img" aria-label="Stiffness and forecasts plotted against bond lengths"></svg>
<p id="selected"></p>
<p id="floor"></p>
<small>Horizontal axis shows both bond lengths as a fraction of the design lengths. Line segments connect separate calculations.</small>
<h3>Forecast error across all held-out groups</h3>
<table><thead><tr><th>Neighborhood</th><th>Original</th><th>Restored</th></tr></thead><tbody id="scores"></tbody></table>
<small>Lower is better. Equal-group root mean squared error in Hartree/bohr². Restoring tension was exploratory. All forecasts use the original 6-31G responses. No models were refit.</small>
<footer>Restricted Hartree–Fock · 25 structures · 4 holdout groups · 7 of 12 atlas fits converged.
<br>Primary receipt SHA-256 @@SOURCE@@</footer>
<script>
const data=@@DATA@@;
const el=x=>document.getElementById(x), scales=[92,96,100,104,108];
const names={CO2:['O','C','O'],N2O:['N','N','O'],HCN:['H','C','N'],HNC:['H','N','C'],FHF:['F','H','F']};
const fmt=x=>(x>=0?'+':'−')+Math.abs(x).toFixed(4);
function line(a,b,c,d,style=''){return '<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="var(--line)" '+style+'/>'}
function txt(x,y,v,a='middle'){return '<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+v+'</text>'}
function probe(name,s,k){
  const svg=el('probe'), w=svg.clientWidth, m=w/2, r=12, gap=Math.min(66,w*.146)*s/100;
  let z=line(m,4,m,96);
  for(let j=0;j<2;j++){
    const c=m*(j+.5), y=49, center=j?35:y;
    z+=line(c-gap,y,c,center,'stroke-width="2.5"')+line(c,center,c+gap,y,'stroke-width="2.5"');
    names[name].forEach((a,i)=>{
      const x=c+(i-1)*gap, yy=i===1?center:y;
      z+='<circle cx="'+x+'" cy="'+yy+'" r="'+r+'" style="fill:var(--popover,Canvas);stroke:var(--ink)"/>'+txt(x,yy+4,a);
    });
    if(!j){z+=txt(c-gap,28,'↔')+txt(c+gap,28,'↔')+txt(c,89,'Visible · axial')}
    else{
      const dy=k<0?-1:1, from=center+dy*14, to=center+dy*31;
      z+=line(c,from,c,to,'style="stroke:var(--a);stroke-width:2.5"')+
      '<path d="M'+(c-4)+' '+(to-dy*5)+' L'+c+' '+to+' L'+(c+4)+' '+(to-dy*5)+'" style="stroke:var(--a);stroke-width:2;fill:none"/>'+txt(c,89,'Hidden · sideways');
    }
  }
  svg.innerHTML=z;
}
function update(){
  const name=el('species').value,s=Number(el('scale').value), a=scales.map(i=>data.rows[name+'-'+i]), j=scales.indexOf(s), r=a[j];
  probe(name,s,r.k);
  el('t').textContent=fmt(r.tension);el('bend').textContent=fmt(r.residual);el('net').textContent=fmt(r.k);
  el('detail').textContent=(r.k<0?'The force encourages the bend. ':'The force resists the bend. ')+
    (r.alt===undefined?'No larger-basis check at this length.':'The larger basis gives '+fmt(r.alt)+
      (r.alt*r.k<0?', reversing the sign.':', with the same sign.'));
  const g=el('plot'), w=g.clientWidth, x=i=>45+i*(w-68)/4, y=v=>9+(.25-v)*420;
  let z='<rect x="'+(x(j)-14)+'" y="9" width="28" height="189" fill="var(--ink)" opacity=".055"/>';
  for(const t of [-.20,-.10,0,.10,.20]){
    z+=line(39,y(t),w-5,y(t),t===0?'style="stroke:var(--ink)"':'')+txt(32,y(t)+4,t.toFixed(2),'end');
  }
  const limited=name==='HCN'||name==='HNC';
  if(limited) z+=line(39,y(data.floor),w-5,y(data.floor),'style="stroke:var(--b);stroke-dasharray:2 3"');
  el('floor').textContent=limited?'The dotted line is a lower bound for the original vote on this group. Any weights satisfying its averaging rule give at least +0.0205, even with perfect neighbor selection. The tension correction changes what is averaged.':'';
  scales.forEach((v,i)=>z+=txt(x(i),215,v+'%'));
  ['original_live','restored_live','k'].forEach((key,l)=>{
    const color=['var(--b)','var(--c)','var(--a)'][l];
    z+='<polyline points="'+a.map((d,i)=>x(i)+','+y(d[key])).join(' ')+'" style="fill:none;stroke:'+color+';stroke-width:2" '+(l===0?'stroke-dasharray="5 4"':'')+'/>';
    a.forEach((d,i)=>{z+='<g transform="translate('+x(i)+' '+y(d[key])+')" fill="'+color+'">'+
     ['<rect x="-3.5" y="-3.5" width="7" height="7"/>','<path d="M0 -5L4.5 4H-4.5Z"/>','<circle r="4"/>'][l]+'</g>'});
  });
  g.innerHTML=z;
  el('selected').textContent='At '+s+'% the map predicted '+fmt(r.original_live)+'. Restoring local tension gave '+fmt(r.restored_live)+' against '+fmt(r.k)+' calculated.';
}
for(const [label,m] of [['Stretch · adaptive','response/live'],['Snapshot · adaptive','static/live'],
    ['Stretch · direct','response/direct'],['Stretch · fixed links','response/fixed'],['Shuffled links','response/shuffled'],['Reference mean','mean']]){
  const row=el('scores').insertRow();
  row.insertCell().textContent=label;data.scores[m].forEach(v=>row.insertCell().textContent=v.toFixed(5));
}
el('species').onchange=el('scale').onchange=update;window.addEventListener('resize',update);update();
</script></body></html>
"""


def render():
    for folder in FOLDER, OUT:
        check(folder)
    summary = json.loads((FOLDER/"summary.json").read_bytes())
    tension = json.loads((FOLDER/"tension.json").read_bytes())
    require(tension["manifest"] == digest(FOLDER/"receipts.sha256"), "Mixed results")
    rows = tension["rows"]
    for key, entry in summary["basis"].items():
        rows[key]["alt"] = entry["larger"]
    for key, entry in json.loads((OUT/"summary.json").read_bytes())["rows"].items():
        rows[key]["alt"] = entry["large"]["k"]
    scores = {k: [summary["force"]["overall"][k]["rmse"], v] for k, v in tension["rmse"].items()}
    floor = json.loads((FOLDER/"floor.json").read_bytes())
    require(floor["manifest"] == tension["manifest"], "Floor input mismatch")
    data = encode(dict(rows=rows, scores=scores, floor=floor["floor"])).decode().strip()
    return PAGE.replace("@@SOURCE@@", digest(FOLDER/"receipts.sha256")).replace("@@DATA@@", data).encode()


if __name__ == "__main__":
    page = render()
    path = FOLDER / "push_pull.html"
    if path.exists():
        require(page == path.read_bytes(), "Comparison changed")
    else:
        with path.open("xb") as f:
            f.write(page)
