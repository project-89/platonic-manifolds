"""Standalone comparison of the two locked tasks. Reads only the archive report."""
import json
from pathlib import Path
import sys

from .report import HERE, summarize

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two molecular properties in ZeroNN</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#232b3c);font:14px/1.4 var(--font-sans,system-ui)}
small,p{font-size:12px;line-height:1.5;color:var(--muted-foreground,#81838a)}
nav,section{display:flex;gap:8px;flex-wrap:wrap}nav{margin:8px 0 14px}
button{background:transparent;color:inherit;padding:6px 10px;border-radius:var(--radius,7px);
border:1px solid var(--border,#bbb);font:inherit;cursor:pointer;font-size:12px}
button[aria-pressed=true]{border-color:var(--foreground,#222);background:var(--secondary,#e4e9ed);font-weight:650}
article{flex:1 1 284px;min-width:0;border:1px solid var(--border,#ccc);border-radius:var(--radius,9px);padding:14px}
h3{font-size:16px;line-height:1.3;margin:0 0 3px}h4{font-weight:600;font-size:12px;margin:14px 0 8px}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th{font-weight:500}td,th{text-align:right;padding:3px 0}td:first-child,th:first-child{text-align:left}
.row{display:grid;grid-template-columns:80px 1fr 42px;align-items:center;gap:7px;margin:9px 0;font-size:12px}
.track{height:12px;background:var(--secondary,#eaeef2);position:relative;border-radius:2px}
.track:after{position:absolute;background:var(--foreground,#222);opacity:.48;width:1px;top:-2px;bottom:-2px;left:50%;content:""}
.fill{height:100%;background:var(--chart-3,#87919e);border-radius:2px}
.focus{background:var(--chart-1,#007c78)}.number{text-align:right;font-variant-numeric:tabular-nums}
hr{border:none;border-top:1px solid var(--border,#ccc);margin:14px 0}
p{margin:9px 0 0}b{font-weight:650}
</style>
<small>PRELIMINARY / EXPLORATORY · I5L &nbsp; / &nbsp; Molecular input</small>
<nav aria-label="Select molecular input"></nav>
<section aria-live="polite"></section>
<p>Each bar shows the number of correct pair assignments. The midpoint marks chance.
The two tests share 17 molecules. Higher mass alone orders 19 of the 20 melting pairs correctly.</p>
<p>CKA compares neighborhoods within the held band. Adjusted CKA removes band equality and linear order.
Tails include the observed value and 999 within-pair swaps. Small tails can accompany tiny effects.</p>
<script>
const data=__DATA__, names={live:'Adaptive 2D',fixed:'Fixed edges',descriptors:'Descriptors',fp:'Fingerprint'};
const f=(n,d=3)=>n.toFixed(d).replace('-','−');
function panel(k,s){
 const t=data[k], a=t.assignment[s], g=t.geometry[s], n=t.population.n;
 const melting=k==='melting';
 const rows=[['atlas','ZeroNN'],['qwen','Qwen 7B'],['ordinal','Two ranks'],['scalar','One code'],['joint','Cell IDs']];
 const bars=rows.map(([code,label])=>{
   let hit=a[code].credit;
   return `<div class="row"><span>${label}</span><div class="track"><div class="fill ${code==='atlas'?'focus':''}" style="width:${hit/n*100}%"></div></div><b class="number">${+f(hit,1)}/${n}</b></div>`;
 }).join('');
 const numbers=[[g.raw.atlas,'ZeroNN'],[g.raw.gaussian,'Random tokens'],[g.adjusted.atlas,'Adjusted ZeroNN']].map(([v,label])=>
   `<tr><td>${label}</td><td>${f(v.actual,5)}</td><td>${f(v.swapped,5)}</td><td>${f(v.tail)}</td></tr>`).join('');
 return `<article><h3>${melting?'Which melts higher?':'Which hydrates more favorably?'}</h3>
 <small>${melting?'Hydration within 0.50 kcal/mol':'Melting point within 7 °C'} · ${n} pairs</small>
 <h4>Assignment after fitting a map</h4>${bars}<hr><h4>Neighborhoods without fitting a map</h4>
 <table><thead><tr><th>Target</th><th>CKA</th><th>Swapped</th><th>Tail</th></tr></thead><tbody>${numbers}</tbody></table></article>`;
}
function choose(key){
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===key)));
 document.querySelector('section').innerHTML=panel('melting',key)+panel('hydration',key);
}
for(const [key,v] of Object.entries(names)){
 let b=document.createElement('button');b.textContent=v;b.value=key;b.onclick=()=>choose(key);document.querySelector('nav').append(b);
}
choose('live');
</script></html>
"""


def render():
    report = summarize(HERE/"scores")
    return PAGE.replace("__DATA__",json.dumps(report["tasks"],sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    path = HERE/"comparison.html"
    text = render()
    if "--write" in sys.argv:
        path.write_text(text)
    elif path.read_text()!=text:
        raise ValueError("Figure changed")
