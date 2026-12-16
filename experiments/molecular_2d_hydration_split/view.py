"""Self-contained visual comparison of the two estimation rules."""
import json
import sys

from .report import HERE, summarize

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>One rotation or two?</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#192840);font:14px/1.4 var(--font-sans,system-ui)}
small,p{font-size:12px;color:var(--muted-foreground,#717684)}p{margin:8px 0 0}
nav,section,.tools{display:flex;gap:8px;flex-wrap:wrap}nav{margin:8px 0}
.tools{justify-content:space-between;align-items:center;margin:6px 0 12px}
button,select{background:transparent;color:inherit;padding:5px 9px;border-radius:var(--radius,7px);
border:1px solid var(--border,#bbb);font:inherit;cursor:pointer;font-size:12px}
select,option{background:var(--background,#fff)}
button[aria-pressed=true]{border-color:currentColor;background:var(--secondary,#edf1f7);font-weight:600}
label{font-size:12px}input{vertical-align:middle;accent-color:var(--chart-1,#1265bb)}
article{flex:1 1 282px;min-width:0;border:1px solid var(--border,#ccc);border-radius:var(--radius,9px);padding:14px}
h3{font-size:16px;line-height:1.3;margin:0 0 5px}
.row{display:grid;grid-template-columns:68px 1fr 43px;align-items:center;gap:8px;margin:12px 0;font-size:13px}
.track{height:15px;background:var(--secondary,#eaeef2);position:relative;border-radius:3px}
.track:after{position:absolute;background:var(--foreground,#222);opacity:.58;width:1px;top:-3px;bottom:-3px;left:50%;content:""}
.fill{height:100%;background:var(--chart-3,#8390a5);border-radius:3px}
.focus{background:var(--chart-1,#1066c5)}.number{text-align:right;font-variant-numeric:tabular-nums}
hr{border:none;border-top:1px solid var(--border,#ddd);margin:13px 0}
.split{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px}
.big{font-size:20px;font-variant-numeric:tabular-nums;margin-top:2px;font-weight:600}
table{width:100%;font-size:12px;border-collapse:collapse}th,td{text-align:right;padding:3px 0;font-variant-numeric:tabular-nums}
th{font-weight:500}th:first-child,td:first-child{text-align:left}
</style>
<small>I5N &nbsp; / &nbsp; PRELIMINARY / EXPLORATORY &nbsp; · &nbsp; Paired reanalysis</small>
<nav aria-label="Measurement source"></nav>
<div class="tools"><select aria-label="Select input and target">
<option value="atlas">Adaptive 2D → calibrated ZeroNN</option>
<option value="legacy">Adaptive 2D → original ZeroNN</option>
<option value="qwen">Adaptive 2D → Qwen 7B</option>
<option value="ordinal">Adaptive 2D → two numerical ranks</option>
<option value="fixed_atlas">Fixed edges → calibrated ZeroNN</option>
<option value="descriptors_atlas">Descriptors → calibrated ZeroNN</option>
<option value="fp_atlas">Fingerprint → calibrated ZeroNN</option>
</select><label><input type="checkbox"> Also match mass gaps</label></div>
<section aria-live="polite"></section>
<p id="note"></p>
<p>Bars count correct assignments. The midpoint marks chance. A separate map uses the reference pairs that vary in the property being tested. The shared map uses all 60 pairs. The two tests can share molecules.</p>
<script>
const data=__DATA__, names={direct:'Direct measurements',indirect:'Indirect estimates',reserved:'Unpaired FreeSolv'};
let group='direct';
const q=s=>document.querySelector(s), check=q('input');
function panel(task,s){
 const t=data[s][task],n=t.n,x=t.arms[q('select').value];
 const bars=[['shared','Shared'],['split','Separate']].map(([key,label])=>{
   const v=x[key].credit;
   return `<div class="row"><span>${label}</span><div class="track"><div class="fill ${key==='split'?'focus':''}" style="width:${v/n*100}%"></div></div><b class="number">${v}/${n}</b></div>`;
 }).join('');
 const changes=[['wins','Corrected'],['losses','Lost'],['unchanged','Unchanged']].map(([k,label])=>
  `<div><small>${label}</small><div class="big">${x.accuracy_delta[k]}</div></div>`).join('');
 return `<article><h3>${task==='melting'?'Melting point':'Hydration free energy'}</h3>
 <small>${task==='melting'?'28':'32'} property-specific reference pairs</small>
 ${bars}<hr><div class="split">${changes}</div><hr>
 <table><thead><tr><th>Mass order</th><th>Shared</th><th>Separate</th></tr></thead>
 <tbody>${[['agree','Agrees'],['reverse','Reverses']].map(([k,label])=>`<tr><td>${label}</td><td>${x.shared[k]}/${n/2}</td><td>${x.split[k]}/${n/2}</td></tr>`).join('')}</tbody></table></article>`;
}
function choose(key){
 group=key;
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===key)));
 check.disabled=key==='reserved';
 if(check.disabled)check.checked=false;
 const s=group+(check.checked?'_gap':'');
 q('section').innerHTML=panel('melting',s)+panel('hydration',s);
 q('#note').textContent=check.checked?'Rematched pairs balance mass order within 25 Da gap ranges. Some repeat the original comparisons.':
 ({direct:'Primary comparison on 50 molecules. The same 18 molecules occur in both tasks.',indirect:'Separate check on 160 molecules with hydration estimated from vapor pressure and solubility.',reserved:'Small check on 23 previously screened molecules from the reference data source.'})[key];
}
for(const [id,label] of Object.entries(names)){
 const b=document.createElement('button');b.textContent=label;b.value=id;b.onclick=()=>choose(id);q('nav').append(b);
}
q('select').onchange=check.onchange=()=>choose(group);choose(group);
</script></html>
"""


def render():
    result,_ = summarize(HERE/"scores")
    views = ("atlas","legacy","qwen","ordinal","fixed_atlas","descriptors_atlas","fp_atlas")
    data = {}
    for group,tasks in result["panels"].items():
        data[group] = {}
        for task,panel in tasks.items():
            arms = {}
            for k in views:
                arm = panel["arms"][k]
                arms[k] = {mode:{f:arm[mode][f] for f in ("credit","agree","reverse")}
                           for mode in ("shared","split")}
                arms[k]["accuracy_delta"] = {f:arm["accuracy_delta"][f] for f in ("wins","losses","unchanged")}
            data[group][task] = dict(n=panel["n"],arms=arms)
    return PAGE.replace("__DATA__",json.dumps(data,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    path = HERE/"comparison.html"
    text = render()
    if "--write" in sys.argv:
        path.write_text(text)
    elif path.read_text()!=text:
        raise ValueError("Figure changed")
