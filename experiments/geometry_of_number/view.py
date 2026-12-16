"""Build a local explainer from all three raw archives. No external requests."""
import json
import sys
from math import gcd

import numpy as np

from . import report, position, order
from .anonymous import study
from .setup import OUT, inputs, sha


def data():
    a = study.summarize(OUT/"anonymous")["summary"]
    b = report.summarize(OUT/"language")["views"]
    c = position.summarize(OUT/"position")["views"]
    trial = order.summarize(OUT/"order")
    table,_ = inputs(OUT/"inputs")
    rings = table["panels"]["both"]+table["panels"]["plain"]
    with np.load(OUT/"language/plain.npz") as z:
        edge = z["edges"][0,:50]
    matches = []
    for r,s in zip(rings,edge):
        pairs = [(abs(x-y),x,y,gcd(x,y),float(v)) for x,y,v in zip(r,r[1:]+r[:1],s)]
        matches.append(list(zip(sorted(pairs[::2]),sorted(pairs[1::2]))))
    return dict(ordered=trial["ordered"]["choices"],product=[[n,v["observed"]["accuracy"],v["shuffled"]["accuracy"]]
                         for n,v in a.items()],rings=matches,views={
        k:dict(inside=v["inside"]["macro"],cross=v["near_crosses"]["macro"],
               far=v["far_crosses"]["macro"],unique=v["unique_bags"],
               matched=v["matched"]["means"],collision=v["collisions"][:1])
        for k,v in c.items()},words=table["texts"][2],
        contrast={k:b["plain"]["raw"]["primary"][k] for k in ("direct","live","frozen")})


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Riemann · The geometry of number</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:14px/1.46 var(--font-sans,system-ui);color:var(--foreground,#182433);
font-variant-numeric:tabular-nums}
p{margin:6px 0 12px}small,.muted{font-size:12px;color:var(--muted-foreground,#636e7e)}
h2{font-size:16px;margin:10px 0 0}h3{font-size:15px;margin:0 0 8px}
nav,.row,.controls,.split{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
nav{margin:10px 0 14px}button,select{font:inherit;font-size:12px;color:inherit;
background:transparent;border:1px solid var(--border,#bbc4cb);border-radius:var(--radius,7px);
padding:6px 10px;cursor:pointer}option{background:var(--background,#fff)}
button[aria-pressed=true]{border-color:currentColor;background:var(--secondary,#e8eef3);font-weight:650}
.split{gap:14px;align-items:stretch}.box{flex:1 1 274px;min-width:0;padding:16px;
border:1px solid var(--border,#cbd5dc);border-radius:var(--radius,9px)}
.line{display:grid;grid-template-columns:106px 1fr 50px;align-items:center;gap:9px;font-size:12px;margin:13px 0}
.line b,td{text-align:right}.track{height:13px;border-radius:2px;background:var(--secondary,#e7ebf1);position:relative}
.track.half:after{content:"";position:absolute;left:50%;width:1px;background:currentColor;opacity:.6;top:-2px;bottom:-2px}
.bar{height:13px;background:var(--chart-1,#2465cf);border-radius:2px}
.accent{background:var(--chart-2,#118278)}.controls{justify-content:space-between;font-size:12px;margin:0 0 9px}
input{flex:1;min-width:76px;accent-color:var(--chart-1,#2465cf)}
.example{padding:9px 0;display:grid;grid-template-columns:52px 1fr;align-items:center;gap:10px}
.num{font-size:22px;font-weight:600}
.term{display:inline-block;padding:2px 4px;margin:2px;background:var(--secondary,#eef2f7);border-radius:4px}
.mark{box-shadow:inset 0 -2px var(--chart-2,#118278)}
hr{border:0;border-top:1px solid var(--border,#cbd5dc);margin:13px 0}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:6px 0;text-align:right}
td:first-child,th:first-child{text-align:left}.box p:last-child{margin-bottom:0}
</style>
<p><strong>Can numbers keep their structure when we erase their names?</strong>
Yes, in a limited sense. A rule for combining coordinates let us recover missing products.
The language map sometimes grouped numbers by their written form. To tell these effects apart,
we need to vary how much information about order the map receives.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>PRELIMINARY / EXPLORATORY · Riemann research program</small>
<nav aria-label="Experiment"></nav>
<section aria-live="polite"></section>
<script>
const d=PAYLOAD, panel=document.querySelector('section'), nav=document.querySelector('nav');
const pct=x=>(100*x).toFixed(1)+'%';
function bar(name,x,special=false,half=true){
 return '<div class="line"><span>'+name+'</span><div class="track '+(half?'half':'')+
  '"><div class="bar '+(special?'accent':'')+'" style="width:'+100*x+
  '%"></div></div><b>'+pct(x)+'</b></div>'
}
const names={words:'English words',plain:'Digits',leading:'Leading space',spaced:'Spaced digits',
 celsius:'Celsius',kelvin:'Kelvin',fahrenheit:'Fahrenheit',reflected:'Reflected'};
function choices(){
 panel.innerHTML='<div class="split"><article class="box"><h3>Which value is closer?</h3>'+
 '<div class="controls">Written form<select aria-label="Written form">'+Object.entries(names).map(([k,v])=>
 '<option value="'+k+'">'+v+'</option>').join('')+'</select></div><div id="bars"></div></article>'+
 '<article class="box"><h3>Identical words, different values</h3><div id="pair"></div>'+
 '<div class="controls"><button id="next">Another pair</button><span>English · 100 to 999</span></div>'+
 '<p class="muted">Pooling discards the word order. Of 900 numbers, 648 have a partner with exactly the same tokens. Even a perfect decoder of those sums can identify at most 64% under uniform sampling.</p>'+
 '<hr><b>What if we keep the order?</b><p class="muted">Separate slots distinguished every phrase. Near-crossing accuracy was still only '+pct(d.ordered[1])+'.</p></article></div>';
 const sel=panel.querySelector("select");
 function change(){
  const x=d.views[sel.value];
  document.getElementById("bars").innerHTML=bar("Both inside",x.inside)+bar("Near crosses",x.cross,true)+
   bar("Far crosses",x.far)+'<p class="muted">The tick marks 50%. The farther option is twice as far away. Crossings refer to hundreds in the original numbers. All 33 gaps count equally.</p><hr>'+
   '<b>'+x.unique+'</b> different sets of tokens for 900 values, counting repeats.'+
   '<p class="muted">With token length matched, inside choices score '+pct(x.matched[0])+' versus '+pct(x.matched[1])+
   ' when the nearer value crosses. '+(sel.value==='words'?'Only 6 gaps qualify here.':'')+'</p>';
 }
 sel.onchange=change; change();
 const pairs=[[123,321],[109,901],[241,142],[576,675],[827,728]];
 let index=0;
 function pair(){
  document.getElementById('pair').innerHTML=pairs[index].map(n=>{
   const tokens=d.words[n-100].trim().split(' ');
   return '<div class="example"><span class="num">'+n+'</span><div>'+tokens.map((t,i)=>
    '<span class="term '+(i===0||i===tokens.length-1?'mark':'')+'">'+t+'</span>').join('')+'</div></div>'
  }).join('');
 }
 document.getElementById('next').onclick=()=>{index=(index+1)%pairs.length;pair()};pair();
}
function products(){
 panel.innerHTML='<div class="split"><article class="box"><h3>Missing products recovered</h3>'+
 d.product.map(([n,x])=>bar(n+' facts',x,false,false)).join('')+
 '<small>Shuffled outputs scored 0% at every budget.</small></article><article class="box">'+
 '<h3>What the solver knew</h3><p>The solver saw anonymous symbols and a partial list of products. We supplied a rule that adding the input coordinates must give the output coordinates.</p>'+
 '<p>All 255 possible answers competed. A tie or no match counted as a miss. At 512 facts every miss involved an absent symbol.</p>'+
 '<small>8 masks of the same table · 512 test questions per mask · exact integer replay</small></article></div>';
}
function rings(){
 panel.innerHTML='<div class="split"><article class="box"><h3>Same numbers and gaps</h3>'+
 '<div class="controls"><span id="num"></span><input aria-label="Comparison index" type="range" min="1" max="50" value="1"></div><div id="match"></div>'+
 '<small>Each pair on the left shares the factor in parentheses. The pairs on the right are coprime.</small></article>'+
 '<article class="box"><h3>How often did shared factors win?</h3>'+
 Object.entries(d.contrast).map(([k,v])=>bar(({direct:"Direct atlas",live:"Adaptive",frozen:"Fixed"})[k],v.wins/v.total)).join('')+
 '<p>The direct and adaptive tests both missed their thresholds. A rise in local alignment did not yield a reliable preference for numbers with shared factors.</p>'+
 '<small>50 disjoint comparisons · plain digits · tick at 50%</small></article></div>';
 const slider=panel.querySelector('input');
 function render(){
  const ring=d.rings[slider.value-1];
  document.getElementById('num').textContent='Set '+slider.value+' / 50';
  document.getElementById('match').innerHTML='<table><tr><th>Shared</th><th>Gap</th><th>Coprime</th></tr>'+
   ring.map(([a,b])=>'<tr><td>'+a[1]+' · '+a[2]+' ('+a[3]+')</td><td>'+a[0]+'</td><td>'+b[1]+' · '+b[2]+'</td></tr>').join('')+
   '</table><p>Direct cosine difference <b>'+ (ring.reduce((s,[a,b])=>s+a[4]-b[4],0)/3).toFixed(4)+'</b></p>';
 }
 slider.oninput=render;render()
}
for(const [title,fn] of [['Written numbers',choices],['Anonymous products',products],['Shared factors',rings]]){
 const b=document.createElement('button');b.textContent=title;nav.append(b);
 b.onclick=()=>{for(const other of nav.children)other.setAttribute('aria-pressed',b===other);fn()};
}
nav.firstChild.click();
</script></html>
"""


if __name__=="__main__":
    page = PAGE.replace("PAYLOAD",json.dumps(data(),separators=(",",":"),allow_nan=False))
    dest = OUT/"comparison.html"
    if "--write" in sys.argv:
        dest.write_text(page)
    if page!=dest.read_text():
        raise ValueError("Changed figure")
    print(sha(dest))
