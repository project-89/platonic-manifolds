"""Interactive view of the archived I5M panels and their matched controls."""
import json
import sys

from .report import HERE, summarize

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Matching molecular properties after balancing mass</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#202435);font:14px/1.45 var(--font-sans,system-ui)}
small,p,.muted{font-size:12px;color:var(--muted-foreground,#737887)}p{margin:9px 0 0}
nav,section,.tools{display:flex;gap:8px;flex-wrap:wrap}nav{margin:8px 0}
.tools{justify-content:space-between;align-items:center;margin:6px 0 13px}
button{background:transparent;color:inherit;padding:6px 11px;border-radius:var(--radius,7px);
border:1px solid var(--border,#bbb);font:inherit;cursor:pointer;font-size:12px}
button[aria-pressed=true]{border-color:currentColor;background:var(--secondary,#e4e9ed);font-weight:650}
label{font-size:12px}input{vertical-align:middle;accent-color:var(--chart-1,#1265bb)}
article{flex:1 1 285px;min-width:0;border:1px solid var(--border,#ccc);border-radius:var(--radius,9px);padding:14px}
h3{font-size:16px;line-height:1.3;margin:0 0 3px}h4{font-size:12px;margin:12px 0 8px}
.row{display:grid;grid-template-columns:100px 1fr 42px;align-items:center;gap:6px;margin:10px 0;font-size:12px}
.track{height:12px;background:var(--secondary,#eaeef2);position:relative;border-radius:2px}
.track:after{position:absolute;background:var(--foreground,#222);opacity:.5;width:1px;top:-2px;bottom:-2px;left:50%;content:""}
.fill{height:100%;background:var(--chart-3,#87919e);border-radius:2px}
.focus{background:var(--chart-1,#007c78)}.number{text-align:right;font-variant-numeric:tabular-nums}
hr{border:none;border-top:1px solid var(--border,#ccc);margin:14px 0}
.split{display:flex;gap:8px}.split>div{flex:1}
.big{font:600 19px/1.25 var(--font-mono,monospace);margin-top:3px}
</style>
<small>PRELIMINARY / EXPLORATORY · I5M &nbsp; / &nbsp; Hydration data source</small>
<nav aria-label="Choose source"></nav>
<div class="tools"><small id="sample"></small><label><input type="checkbox"> Also match mass gaps</label></div>
<section aria-live="polite"></section>
<p id="info"></p>
<p>Bars show correct assignments. The midpoint marks chance. The two ranks use the same molecular coordinates with numerical targets. Qwen uses the original wording. The mass curve uses only the first three powers of standardized mass.</p>
<script>
const data=__DATA__, names={direct:'Direct measurements',indirect:'Indirect estimates',reserved:'Unpaired FreeSolv'};
let group='direct';
const q=s=>document.querySelector(s), check=q('input');
function panel(task,s){
 const t=data[s][task],a=t.assignment,n=t.n,x=a.atlas;
 const rows=[['atlas','ZeroNN selected'],['legacy','ZeroNN original'],['ordinal','Two ranks'],['mass_ordinal','Mass curve'],['qwen','Qwen 7B']];
 const bars=rows.map(([key,label])=>{
   const v=a[key].credit;
   return `<div class="row"><span>${label}</span><div class="track"><div class="fill ${key==='atlas'?'focus':''}" style="width:${v/n*100}%"></div></div><b class="number">${v}/${n}</b></div>`;
 }).join('');
 return `<article><h3>${task==='melting'?'Melting point':'Hydration free energy'}</h3>
 <small>${task==='melting'?'Similar hydration':'Similar melting point'} · ${n} pairs</small>
 ${bars}<hr><h4>Selected ZeroNN wording by mass order</h4>
 <div class="split"><div><small>Mass agrees</small><div class="big">${x.agree}/${n/2}</div></div>
 <div><small>Mass reverses</small><div class="big">${x.reverse}/${n/2}</div></div></div></article>`;
}
function choose(key){
 group=key;
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===key)));
 check.disabled=key==='reserved';
 if(check.disabled)check.checked=false;
 const s=group+(check.checked?'_gap':'');
 q('#sample').textContent=check.checked?'Balanced within each 25 Da gap range':({direct:'50 molecules across the two tasks',indirect:'160 molecules across the two tasks',reserved:'23 previously screened molecules'})[key];
 q('section').innerHTML=panel('melting',s)+panel('hydration',s);
 q('#info').textContent=(key==='direct'?'Primary cohort. ':key==='reserved'?'Small diagnostic from the reference data source. ':'Separate estimates from vapor pressure and solubility. ')+(check.checked?'Rematched pairs can overlap the original set.':'Both tasks can use the same molecule.')+' Choosing the heavier molecule for the larger numerical value scores exactly 50%.';
}
for(const [id,label] of Object.entries(names)){
 const b=document.createElement('button');b.textContent=label;b.value=id;b.onclick=()=>choose(id);q('nav').append(b);
}
check.onchange=()=>choose(group);choose(group);
</script></html>
"""


def render():
    report = summarize(HERE/"scores")
    data = {g:{t:dict(n=r["n"],assignment={k:{f:a[f] for f in ("credit","agree","reverse")}
            for k,a in r["assignment"].items() if k in ("atlas","legacy","ordinal","mass_ordinal","qwen")})
            for t,r in tasks.items()} for g,tasks in report["panels"].items()}
    return HTML.replace("__DATA__",json.dumps(data,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    path = HERE/"comparison.html"
    text = render()
    if "--write" in sys.argv:
        path.write_text(text)
    elif path.read_text()!=text:
        raise ValueError("Figure changed")
