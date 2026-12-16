"""I5P. Interactive comparison from the archived measurements."""
import json
import sys

from .report import HERE, digest, summarize


def data():
    samples = summarize(HERE/"scores")["samples"]
    out = {}
    for k,s in samples.items():
        def select(name,keys):
            return [[label,s[name][key]["actual"],s[name][key]["tail"]] for key,label in keys]
        out[k] = dict(n=s["eligible"],total=s["total"],pairs=s["pairs"],groups=len(s["groups"]),
            geometry=select("geometry",[("live","Adaptive"),("fixed","Fixed"),("fp","Fingerprint"),
                               ("descriptors","Descriptors"),("logp","LogP"),("mass","Mass")]),
            order=select("ordering",[("atlas","ZeroNN"),("ordinal","Order only"),("counts","Token counts"),
                           ("fixed","Fixed + words"),("fp","FP + words"),("logp","LogP"),("mass","Mass")]),
            reference=s["reference_swaps"]["tail"],gap=s["large"]["atlas"])
    return out


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Does molecular similarity carry hydration information?</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,#263449);font-variant-numeric:tabular-nums}
p{margin:6px 0 12px}small,.note,.key{font-size:12px;color:var(--muted-foreground,#617180)}
h2{font-size:15px;margin:0 0 5px}h3{font-size:14px;margin:16px 0 4px}
nav,main{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}
button{background:transparent;color:inherit;font:inherit;font-size:12px;border:1px solid var(--border,#bbc3cb);
border-radius:var(--radius,7px);padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:var(--secondary,#edf2f7);border-color:currentColor;font-weight:650}
main{gap:12px}article{flex:1 1 287px;min-width:0;padding:16px;border:1px solid var(--border,#d3dce5);border-radius:var(--radius,10px)}
.row{display:grid;grid-template-columns:92px 1fr 46px 37px;align-items:center;gap:5px;font-size:12px;margin:11px 0}
.row span:nth-last-child(-n+2){text-align:right}.key{font-size:11px;margin:15px 0 7px}
.track{height:12px;background:var(--secondary,#ecf2f7);position:relative;border-radius:3px}
.track:after{content:"";position:absolute;left:var(--zero);top:-2px;bottom:-2px;width:1px;background:currentColor;opacity:.55}
.fill{position:absolute;top:0;height:100%;background:var(--chart-2,#158579);border-radius:3px}
.first{font-weight:650}.first .fill{background:var(--chart-1,#316cd9)}
.foot{border-top:1px solid var(--border,#cfd6df);padding-top:9px;margin-top:14px}
</style>
<h2>Can molecular structure tell us how a compound behaves in water?</h2>
<p>Similar structures tended to have similar hydration measurements. The words gave a weaker guide to which compound had the higher value. A local comparison with known molecules could help test why.</p>
<h3>Technical Details &amp; Receipts</h3>
<small>PRELIMINARY / EXPLORATORY &nbsp; · &nbsp; I5P &nbsp; · &nbsp; Direct hydration data</small>
<nav aria-label="Choose a sample"></nav>
<section aria-live="polite"><div id="sample" class="note"></div><main></main></section>
<p class="note">Each tail compares the observed score with 999 within-group shuffles. A small tail means few shuffles matched the score. Only the strict test was primary. The panels overlap.</p>
<p class="note">Fixed holds molecular connections constant. Fingerprints (FP) encode local structure, and logP estimates how a compound partitions between oil and water. All wording comparisons use the same reference pairs. The clearer gaps exclude measurements less than 0.5 kcal/mol apart after accounting for their ranges.</p>
<script>
const data=DATA,nav=document.querySelector('nav');
const samples={strict:['Strict','Close structural relatives excluded · four hydration bands'],
coarse:['Wider bands','Same structural screen · three hydration bands'],
broad:['Broader sample','Close structural relatives allowed · four hydration bands'],
source:['Source only','Same structural screen · no hydration bands']};
const pct=x=>(100*x).toFixed(1)+'%';
function row(label,x,t,order,i){
 const lo=order ? .4 : -.1,hi=order ? .7 : .2,z=order ? .5 : 0;
 const pos=v=>100*(v-lo)/(hi-lo),width=Math.abs(pos(x)-pos(z));
 return '<div class="row '+(i?'':'first')+'"><span>'+label+'</span><div class="track" style="--zero:'+pos(z)+'%"><div class="fill" style="left:'+Math.min(pos(x),pos(z))+'%;width:'+width+'%"></div></div><span>'+(order?pct(x):Math.abs(x)<.0005?'≈0':x.toFixed(3))+'</span><span>'+t.toFixed(3)+'</span></div>';
}
function chart(d,order){
 const items=order?d.order:d.geometry;
 const heading=order?'Which value is higher?':'Do the distances agree?';
 const scale=order?'Accuracy from 40% to 70% · tick at 50%':'Alignment from −0.1 to 0.2 · tick at zero';
 let html='<article><h2>'+heading+'</h2><div class="note">'+scale+'</div><div class="row key"><span>Method</span><span></span><span>'+(order?'Correct':'CKA')+'</span><span>Tail</span></div>';
 items.forEach(([label,x,t],i)=>html+=row(label,x,t,order,i));
 const note=order?'ZeroNN reached '+pct(d.gap)+' for clearer gaps. Its reference-swap tail across all gaps was '+d.reference.toFixed(3)+'.':
 'Adaptive and fixed use the same molecular inputs. These scores compare distances before any language mapping.';
 return html+'<div class="note foot">'+note+'</div></article>';
}
function draw(id){
 for(const b of nav.children)b.setAttribute('aria-pressed',b.value===id);
 const d=data[id];
 document.querySelector('#sample').textContent=samples[id][1]+'. '+d.n+' of '+d.total+' molecules in '+d.groups+' groups by source, with '+d.pairs.toLocaleString('en-US')+' overlapping comparisons.';
 document.querySelector('main').innerHTML=chart(d,false)+chart(d,true);
}
for(const [id,[label]] of Object.entries(samples)){
 const b=document.createElement('button');b.textContent=label;b.value=id;b.onclick=()=>draw(id);nav.append(b);
}
draw('strict');
</script></html>
"""


if __name__=="__main__":
    page = PAGE.replace("=DATA,","="+json.dumps(data(),separators=(",",":"))+",")
    path = HERE/"comparison.html"
    if "--write" in sys.argv:
        path.write_text(page)
    elif page!=path.read_text():
        raise ValueError("Changed comparison")
    print(digest(path))
