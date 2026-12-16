"""Render the I5O comparison directly from the two sets of archived draws."""
import json
import sys

from . import bare
from .report import GROUPS, HERE, LINKS, digest, summarize


def data():
    scores = summarize(HERE/"scores")["samples"]
    control = bare.report(HERE/"bare")["samples"]
    out = {}
    for name in GROUPS:
        panel = scores[name]
        row = out[name] = {k:panel[k] for k in ("eligible","total","sizes")}
        for key,axis in panel["axes"].items():
            links = [axis["links"][l] for l in LINKS]
            raw = [axis["numeric"]["live"],*(x["raw"]["atlas"] for x in links)]
            adj = [axis["numeric"]["both_adjusted"],*(x["adjusted"] for x in links)]
            c = axis["choices"]
            row[key] = dict(raw=raw,adjusted=adj,choices=[
                c["live"],c["mass"],c["counts"],control[name][key]["choice"],c["atlas"]])
    return out


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>I5O · Continuous properties inside matched groups</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#202838);font:14px/1.42 var(--font-sans,system-ui);
font-variant-numeric:tabular-nums}
small,p,.meta{font-size:12px;color:var(--muted-foreground,#607080)}
p{margin:9px 0}nav,header,section,.line{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header,.line{justify-content:space-between}header{margin:10px 0 6px}
button{padding:5px 9px;background:transparent;color:inherit;border:1px solid var(--border,#cad1d8);
font:inherit;font-size:12px;cursor:pointer;border-radius:var(--radius,7px)}
button[aria-pressed=true]{background:var(--secondary,#ecf2f7);font-weight:650;border-color:currentColor}
label{font-size:12px}input{vertical-align:middle;accent-color:var(--chart-1,#1574b1)}
section{align-items:stretch;gap:12px}article{min-width:0;flex:1 1 290px;border:1px solid var(--border,#d4dce4);
border-radius:var(--radius,9px);padding:16px}
h2{font-size:16px;line-height:1.3;margin:0 0 12px}h3{font-size:13px;margin:0}
.line{font-size:12px;margin-top:10px;gap:2px}.meta{font-size:11px}
.track{position:relative;border-radius:3px;background:var(--secondary,#ecf2f7);height:11px;margin-top:4px}
.track::after{content:"";position:absolute;left:var(--zero);width:1px;background:currentColor;
top:-2px;bottom:-2px;opacity:.55}
.fill{position:absolute;top:0;height:100%;border-radius:2px;background:var(--chart-1,#1574b1)}
.alt{background:var(--chart-3,#8598ad)}.control{background:var(--chart-2,#188778)}
hr{margin:17px 0 13px;border:0;border-top:1px solid var(--border,#d4dce4)}
.choice{display:grid;grid-template-columns:110px 1fr 47px;align-items:center;gap:6px;font-size:12px;margin-top:9px}
.choice .track{margin:0}.score{text-align:right}strong{font-weight:650}
</style>
<small>I5O &nbsp; · &nbsp; PRELIMINARY / EXPLORATORY &nbsp; · &nbsp; No fitted map or LLM</small>
<header><nav aria-label="Measurement source"></nav>
<label><input type="checkbox" id="adj"> Adjust for size, rank and tokens</label></header>
<p id="cohort"></p>
<section aria-live="polite"></section>
<p id="method"></p>
<p>Each choice compares two neighbors of one molecule. The tick marks 50% credit for tied bands.
Sentences include the value. The post hoc control keeps just the number. Both use ZeroNN and average
digits and words in two units.</p>
<script>
const data=DATA,nav=document.querySelector('nav'),adj=document.querySelector('#adj');
let panel='direct';
for(const [id,label] of Object.entries({direct:'Direct',unused:'Additional direct',indirect:'Indirect'})){
 const b=document.createElement('button'); b.textContent=label;b.value=id;
 b.onclick=()=>{panel=id;show()}; nav.append(b);
}
function track(x,min,max,origin,cls=''){
 const pos=v=>100*(v-min)/(max-min),start=pos(min<0?Math.min(x,0):0);
 const width=100*Math.abs(x)/(max-min);
 return '<div class="track" style="--zero:'+pos(origin)+'%"><div class="fill '+cls+
 '" style="left:'+start+'%;width:'+width+'%"></div></div>';
}
function chart(title,v){
 const metrics=adj.checked?v.adjusted:v.raw;
 const labels=['2D ↔ value','ZeroNN ↔ value','2D ↔ ZeroNN'];
 const names=['2D structure','Molecular mass','Token counts','Number alone','Full sentence'];
 let html='<article><h2>'+title+'</h2><h3>Geometry agreement</h3><div class="meta">'+
 (adj.checked?'Residual score':'Centered kernel alignment')+' · −0.1 to 0.5</div>';
 metrics.forEach((m,i)=>{
  html+='<div class="line"><span>'+labels[i]+'</span><span><strong>'+m.actual.toFixed(3)+
  '</strong> &nbsp; tail '+m.tail.toFixed(3)+'</span></div>'+track(m.actual,-.1,.5,0);
 });
 html+='<hr><h3>Which value is closer?</h3><div class="meta">Unadjusted neighbor choices · 0 to 100%</div>';
 v.choices.forEach((x,i)=>{
  html+='<div class="choice"><span>'+names[i]+'</span>'+track(x,0,1,.5,i===4?'':i===3?'control':'alt')+
  '<span class="score">'+(100*x).toFixed(1)+'%</span></div>';
 });
 return html+'</article>';
}
function show(){
 for(const b of nav.children)b.setAttribute('aria-pressed',b.value===panel);
 const d=data[panel];
 document.querySelector('#cohort').textContent=d.eligible+' of '+d.total+' molecules in '+d.sizes.length+
 ' groups matched on both property bands. '+({direct:'Primary reanalysis.',unused:'Screened earlier and previously unscored.',indirect:'Hydration estimated from solubility and vapor pressure.'})[panel];
 document.querySelector('section').innerHTML=chart('Melting point',d.mp)+chart('Hydration free energy',d.dg);
 document.querySelector('#method').textContent=(adj.checked?
 'The residual scores remove size from structure, rank from values and token overlap from language. The scale is unchanged. ':
 'Positive scores indicate similar patterns of distances. The tick marks zero. ')+
 'Tails compare each score with 999 within-group shuffles. The primary test required all six direct comparisons to pass.';
}
adj.onchange=show;show();
</script></html>
"""


if __name__=="__main__":
    page = PAGE.replace("=DATA,", "="+json.dumps(data(),separators=(",",":"))+",")
    path = HERE/"comparison.html"
    if "--write" in sys.argv:
        path.write_text(page)
    elif path.read_text()!=page:
        raise ValueError("Figure changed")
    print(digest(path))
