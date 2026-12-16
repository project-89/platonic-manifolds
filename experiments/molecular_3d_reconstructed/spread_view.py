"""M3D-13. Build the local comparison from the sealed observations and forecasts."""

import json

from .adapter import digest, require
from .native_run import check, encode
from .spread_run import OUT, read
from .spread_score import LIBRARIES
from .tension_score import PRIMARY

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How far can the molecular atlas reach?</title>
<style>
:root{--ink:var(--foreground,CanvasText);--quiet:color-mix(in srgb,var(--ink) 76%,transparent);
--line:var(--border,#ccc);--old:var(--chart-1,#3574ca);--wide:var(--chart-2,#179074);
--gold:var(--chart-3,#b67320)}
body{margin:0;font:14px/1.46 var(--font-sans,system-ui);color:var(--ink);font-variant-numeric:tabular-nums}
h1,h2,h3{font-size:17px;letter-spacing:-.015em;margin:0 0 6px}h2,h3{margin-top:16px}
h3{font-size:15px}p{margin:6px 0}small,footer,.quiet,label{font-size:12px;color:var(--quiet)}
.picks,.row,.legend{display:flex;gap:8px 14px;margin:10px 0;flex-wrap:wrap}
.legend{font-size:12px;align-items:center}.legend b{font-size:16px}
label{flex:1;min-width:116px}select{display:block;width:100%;margin:4px 0 0;padding:6px;
border:1px solid var(--line);border-radius:6px;font:inherit;font-size:14px;
background:var(--popover,Canvas);color:var(--ink)}
button{flex:1;cursor:pointer;border-radius:6px;border:1px solid var(--line);font:inherit;color:var(--ink);
background:transparent;padding:6px 1px}
button[aria-pressed=true]{border-color:var(--old);background:color-mix(in srgb,var(--old) 12%,transparent)}
.row>div{flex:1;border-top:1px solid var(--line);padding-top:7px}
.row strong{font-size:17px;display:block}svg{display:block;width:100%;height:212px}
svg text{font:12px var(--font-sans,system-ui);fill:var(--ink)}
table{width:100%;font:inherit;font-size:13px;border-collapse:collapse}
table:first-of-type{table-layout:fixed}th,td{text-align:right;border-bottom:1px solid var(--line);padding:5px 1px}
td:first-child,th:first-child{text-align:left}
footer{overflow-wrap:anywhere;margin-top:12px}.mark{font-weight:650}
@media(max-width:450px){.legend,.row{gap:7px}.legend,table,small{font-size:11px}
.row strong{font-size:15px}svg text{font-size:11px}.picks{gap:7px}select{font-size:13px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We asked whether a map with more varied examples could better predict how an unfamiliar molecule would bend. It did. A wider range helped the map match both strong and weak resistance, especially when bonds were stretched. Direct comparison still had a small edge over letting connections adjust. Next we should check whether the same improvement holds when neighboring bonds change by different amounts.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-13 · PRELIMINARY / EXPLORATORY · 25 examples per map · 16 held-out structures</small>
<h3>Does a wider range improve predictions?</h3>
<div class="picks">
<label>Calculation<select id="level"><option value="large">Primary</option>
<option value="fixed_length">Fixed lengths</option><option value="small">Smaller basis</option></select></label>
<label>Compare errors by<select id="group"><option value="groups">Composition</option>
<option value="scales">Bond length</option></select></label></div>
<table aria-label="Forecast error by library"><thead><tr><th id="header">Molecule</th>
<th>Original</th><th>Short only</th><th>Long only</th><th>Wide</th>
</tr></thead><tbody id="errors"></tbody></table>
<p class="quiet">Root mean square error in Hartree/bohr². Shorter bars mean smaller errors. The original map spans 92–108% of design length. Short and long extend one side each. Wide extends both to 84–116%, preserving the mean.</p>
<h3>Could a different vote have reached the measured response?</h3>
<div class="picks"><label>Test molecule<select id="molecule">
<option>FCN</option><option selected>FCO⁺</option><option>HCC⁻</option><option>NNH⁺</option>
</select></label><label>Prediction rule<select id="method">
<option value="response/live/split">Adaptive links</option>
<option value="response/fixed/split">Fixed links</option>
<option value="response/direct/split">Direct similarity</option>
<option value="response/shuffled/split">Shuffled links</option>
<option value="static/live/split">Static features</option>
<option value="mean/split">Mean resistance</option></select></label></div>
<div id="lengths" class="row" role="group" aria-label="Design length"></div>
<div class="legend"><span><b>━</b> Allowed range</span><span>● Prediction</span><span>◆ Calculated response</span></div>
<svg id="plot" role="img" aria-label="Voting intervals, forecast and calculated response"></svg>
<div class="row" id="numbers" aria-live="polite"></div>
<p id="interpret"></p>
<p class="quiet">Negative encourages a further bend. Positive pushes back. The colored lines span what the examples could predict with the allowed weights. The dots show the chosen predictions. The dashed line marks zero.</p>
<h3>What changed in the adaptive forecast?</h3>
<table><thead><tr><th>Adaptive forecast</th><th>Response</th><th>Absolute error</th></tr></thead>
<tbody id="stages"></tbody></table>
<p class="quiet">The middle step keeps the original votes in their slots while replacing the examples. The final step adjusts the votes for those new examples.</p>
<footer id="footer"></footer>
<script>
const data=@@DATA@@, el=id=>document.getElementById(id), names=['Original','Shorter','Longer','Wide'],
species=['FCN','FCO⁺','HCC⁻','NNH⁺'], scales=['90','96','100','108'], libs=['original','compressed','stretched','wide'],
primary='response/live/split', fmt=v=>v.toFixed(4).replace('-','−');
let selected=0;
function add(id,parts,mark=false){
 const tr=el(id).insertRow();if(mark)tr.className='mark';
 parts.forEach(v=>tr.insertCell().textContent=v)
}
function graph(arms,y){
 const svg=el('plot'), width=svg.clientWidth, left=width>440?84:62, right=width-22;
 const range=[0,y,...arms.flatMap(r=>[r.lo,r.hi,r.p])], a=Math.min(...range), b=Math.max(...range);
 const dx=(b-a)*.07, x=v=>left+(v-a+dx)*(right-left)/(b-a+2*dx);
 svg.replaceChildren();
 function shape(tag,attr,words){
  const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
  Object.entries(attr).forEach(([key,v])=>e.setAttribute(key,v));
  if(words!==undefined)e.textContent=words; svg.append(e);
 }
 for(let i=0;i<5;i++){
  const v=a+(b-a)*i/4, xx=x(v);
  shape('line',{x1:xx,x2:xx,y1:12,y2:180,stroke:'var(--line)'});
  shape('text',{x:xx,y:201,'text-anchor':'middle'},v.toFixed(2).replace('-','−'))
 }
 shape('line',{x1:x(0),x2:x(0),y1:10,y2:180,stroke:'var(--quiet)','stroke-dasharray':'3 3'});
 arms.forEach(({lo,hi,p},i)=>{
  const h=31+i*43,c=i===0?'var(--old)':i===3?'var(--wide)':'var(--quiet)';
  shape('text',{x:0,y:h+4},names[i]);
  shape('line',{x1:x(lo),x2:x(hi),y1:h,y2:h,stroke:c,'stroke-width':6,opacity:.55});
  for(const v of [lo,hi])shape('line',{x1:x(v),x2:x(v),y1:h-6,y2:h+6,stroke:c,'stroke-width':2});
  shape('circle',{cx:x(p),cy:h,r:6,fill:c,stroke:'var(--background,Canvas)','stroke-width':1.5});
  shape('line',{x1:x(y),x2:x(y),y1:h-12,y2:h+7,stroke:'var(--ink)','stroke-width':1.15});
  shape('path',{d:'M '+x(y)+' '+(h-19)+' l 5 5 -5 5 -5 -5 Z',fill:'var(--ink)'});
 })
}
function update(){
 const mode=el('level').value,s=data[mode],g=el('group').value,comp=g==='groups',
 j=el('molecule').selectedIndex,n=4*j+selected,y=s.y[n],key=el('method').value;
 el('header').textContent=comp?'Molecule':'Length';
 el('errors').replaceChildren();
 const ceiling=Math.max(...libs.flatMap(l=>s.libs[l][g]));
 (comp?species:scales).concat('All').forEach((label,i)=>{
   const cells=libs.map(l=>{
    const r=s.libs[l],v=i===4?r.overall:r[g][i];return fmt(v)
   });
   add('errors',[label+(comp||i===4?'':'%'),...cells],i===4);
   const t=el('errors').rows[i];
   libs.forEach((l,k)=>{
     const fill=k===0?'var(--old)':k===3?'var(--wide)':'var(--quiet)';
     const r=s.libs[l], pct=90*(i===4?r.overall:r[g][i])/ceiling;
     const color='color-mix(in srgb,'+fill+' 14%,transparent)';
     t.cells[k+1].style.background='linear-gradient(90deg,transparent '+(100-pct)+'%,'+color+' '+(100-pct)+'%)'
   });
 });
 [...el('lengths').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===selected));
 const arms=libs.map(l=>{let row=s.libs[l];return {lo:row.lo[n],hi:row.hi[n],p:row.p[key][n]}});
 graph(arms,y);
 el('numbers').replaceChildren();
 for(const [label,v] of [['Original',arms[0].p],['Wide',arms[3].p],['Calculated',y]]){
  const div=document.createElement('div');div.innerHTML='<small>'+label+'</small><strong>'+fmt(v)+'</strong>';
  el('numbers').append(div)
 }
 const within=r=>y>=r.lo&&y<=r.hi, old=within(arms[0]), wide=within(arms[3]);
 el('interpret').textContent=(old?(wide?'Both ranges include this result.':'Only the original range includes this result.'):
 (wide?'Widening brought this result inside the range.':'Neither range includes this result.'))+
 ' The wide forecast is '+(Math.abs(arms[3].p-y)<Math.abs(arms[0].p-y)?'closer.':
 Math.abs(arms[3].p-y)>Math.abs(arms[0].p-y)?'farther away.':'equally close.');
 el('stages').replaceChildren();
 for(const [label,v] of [['Original',s.libs.original.p[primary][n]],['New examples',s.libs.wide.p.substitute[n]],['New votes',s.libs.wide.p[primary][n]]]){
  add('stages',[label,fmt(v),fmt(Math.abs(v-y))])
 }
 el('footer').textContent='Coverage · '+s.coverage+'   /   Settling · '+s.settling+
  '. '+(mode==='large'?'Primary verdicts.':'Sensitivity check only.')+
  ' Prescribed structures in restricted Hartree–Fock. Manifest SHA-256 @@HASH@@';
}
scales.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s+'%';b.onclick=()=>{selected=i;update()};el('lengths').append(b)});
document.querySelectorAll('select').forEach(e=>e.onchange=update);window.addEventListener('resize',update);update();
</script></body></html>
"""


def render():
    check(OUT)
    s = json.loads((OUT/"summary.json").read_bytes())
    preds = read("forecasts")["predictions"]
    data = {}
    for level in ("large", "small", "fixed_length"):
        a = s[level]
        libs = {}
        for key in LIBRARIES:
            row = a["libraries"][key]
            blind = preds["small" if level == "small" else "large"][key]
            iv = blind["interval"]
            libs[key] = dict(p=blind["pred"], lo=iv["lower"], hi=iv["upper"],
                             overall=row["overall"][PRIMARY]["rmse"],
                             groups=[row["groups"][g][PRIMARY]["rmse"] for g in ("FCN", "FCO", "HCC", "NNH")],
                             scales=[row["scales"][g][PRIMARY]["rmse"] for g in ("90", "96", "100", "108")])
        data[level] = dict(y=a["truth"], coverage=a["coverage"], settling=a["settling"], libs=libs)
    return PAGE.replace("@@DATA@@", encode(data).decode().strip()).replace(
        "@@HASH@@", digest(OUT/"receipts.sha256")).encode()


if __name__ == "__main__":
    page = render()
    path = OUT/"comparison.html"
    if path.exists():
        require(page == path.read_bytes(), "Comparison changed")
    else:
        with path.open("xb") as stream:
            stream.write(page)
