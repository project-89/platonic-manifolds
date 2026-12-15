"""Generate a local, interactive explanation with the preregistered contrasts."""
import argparse
import json
from pathlib import Path


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Molecular coverage and name ranking</title>
<style>
:root{--match:var(--chart-2,#008573);--other:var(--chart-5,#cb7334);--point:var(--chart-1,#2464c9);--line:var(--border,#d2dae4);--dim:var(--muted-foreground,#5a6575)}
*{box-sizing:border-box}body{font:14px/1.4 var(--font-sans,system-ui,sans-serif);margin:0;color:var(--foreground,#1c2735);font-variant-numeric:tabular-nums}
h2{font-size:15px;margin:0 0 4px}p{margin:3px 0;color:var(--dim);font-size:12px}
.demo{display:grid;grid-template-columns:44% 56%;align-items:center;margin:8px 0 12px}
svg{width:100%;height:196px;display:block}text{font-family:inherit;font-size:12px}
button{cursor:pointer;font:inherit;font-size:12px;border:1px solid var(--line);padding:6px 10px;color:inherit;background:transparent;border-radius:var(--radius,6px)}
button[aria-pressed=true]{background:var(--secondary,#e6eefb);border-color:var(--point)}
.buttons{display:flex;gap:5px;flex-wrap:wrap}
.scores{margin-top:9px}.score{display:grid;grid-template-columns:99px 1fr 50px;align-items:center;height:27px;font-size:13px;gap:7px}
.score b{text-align:right}.bar{height:8px;background:var(--line);border-radius:3px}.bar i{height:8px;display:block;border-radius:3px}
#margin{font-weight:600;margin:8px 0 0;font-size:14px}
section{border-top:1px solid var(--line);padding-top:12px}
.row{display:grid;grid-template-columns:1fr .74fr .8fr .65fr 2.3fr;align-items:center;gap:8px;font-size:13px;text-align:right;height:34px}
.row>*:first-child{text-align:left}.row.header,.axis{font-size:12px;color:var(--dim);height:24px}
.gauge{position:relative;height:34px;margin:0 9px}
.gauge i,.gauge b,.gauge em{position:absolute;display:block}
.gauge i{height:100%;border-left:1px dashed var(--line)}
.gauge i.zero{border-left:1px solid var(--dim)}
.gauge b{height:3px;top:15px;border-radius:3px;background:currentColor}
.gauge em{width:10px;height:10px;border-radius:50%;top:11.5px;transform:translateX(-50%);background:currentColor}
.axis{grid-column:5;position:relative;margin:0 9px}
.axis span{position:absolute;transform:translateX(-50%);top:1px}
@media(max-width:560px){
 .demo{display:block}.buttons{justify-content:center}svg{height:168px}
 .row{grid-template-columns:1fr .73fr .8fr .7fr;gap:3px;height:55px}
 .gauge,.axis{grid-column:1/-1;margin:0 13px}.row.header>:last-child{display:none}
 .row:last-child{height:22px}
}
</style></head><body>
<h2>Why keeping more of a molecule can reverse the match</h2>
<p>PROVEN (Lean 4) · A two-dimensional example with perfect full alignment. Switch the retained axis to see which name wins.</p>
<div class="demo">
<svg viewBox="0 0 278 197" role="img" aria-label="Correct name and query at (0.6, 0.8), alternative at (0, 1). The blue ring shows the normalized prediction.">
<path d="M39 21V167H192" stroke="var(--dim)" fill="none"/>
<path d="M39 27 A140 140 0 0 1 179 167" stroke="var(--line)" stroke-dasharray="4 3" fill="none"/>
<path d="M123 167V55H39" stroke="var(--line)" stroke-dasharray="4 3" fill="none"/>
<path d="M39 167L123 55" stroke="var(--match)" stroke-width="2"/>
<line id="arrow" x1="39" y1="167" x2="39" y2="27" stroke="var(--point)" stroke-width="3" stroke-opacity=".77"/>
<circle cx="123" cy="55" r="5" fill="var(--match)"/>
<circle cx="39" cy="27" r="5" fill="var(--other)"/>
<circle id="tip" cx="39" cy="27" r="9" fill="none" stroke="var(--point)" stroke-width="2.5"/>
<text x="54" y="22" fill="currentColor">Other name</text>
<text x="137" y="50" fill="currentColor">Query = correct</text>
<text x="137" y="65" fill="var(--dim)">(0.6, 0.8)</text>
<text x="8" y="31" fill="var(--dim)">1</text>
<text x="177" y="186" fill="var(--dim)">1</text>
<text x="39" y="186" fill="var(--point)">○ Prediction</text>
</svg>
<div>
<div class="buttons"><button data-i="0">Horizontal</button><button data-i="1">Vertical</button><button data-i="2">Both axes</button></div>
<div class="scores" aria-live="polite">
<div class="score">Coverage<div class="bar"><i style="background:var(--point)"></i></div><b></b></div>
<div class="score">Correct name<div class="bar"><i style="background:var(--match)"></i></div><b></b></div>
<div class="score">Other name<div class="bar"><i style="background:var(--other)"></i></div><b></b></div>
<div id="margin"></div></div>
<p>Coverage is squared length retained. Name scores use the direction after normalization.</p>
</div></div>
<section>
<h2>Three-way name-state retrieval on 165 held-out drugs</h2>
<p>PRELIMINARY / EXPLORATORY · 96 selected references compared with 24 random sets of 96. Chance is 33.33%.</p>
<div class="row header"><div>Readout</div><div>Random</div><div>Selected</div><div>Δ pp</div><div style="text-align:center">Selected − random</div></div>
<div id="effects"></div>
<p>Dots show differences in percentage points. Lines show descriptive 95% intervals resampling the 23 therapeutic classes.</p>
</section>
<script>
const $=id=>document.getElementById(id);
const buttons=document.querySelectorAll('button');
function show(i){
 const [x,y,e]=[[1,0,.36],[0,1,.64],[.6,.8,1]][i];
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 const a=x*.6+y*.8, b=y;
 $('arrow').setAttribute('x2',39+140*x);$('arrow').setAttribute('y2',167-140*y);
 $('tip').setAttribute('cx',39+140*x);$('tip').setAttribute('cy',167-140*y);
 document.querySelectorAll('.score').forEach((el,j)=>{
  const n=[e,a,b][j]; el.querySelector('i').style.width=100*n+'%';
  el.querySelector('b').textContent=j===0?Math.round(100*n)+'%':n.toFixed(2);
 });
 $('margin').textContent=(a>b?'Correct name':'Other name')+' wins by '+Math.abs(a-b).toFixed(2);
}
buttons.forEach((b,j)=>b.onclick=()=>show(j)); show(1);
const ticks=[-4,0,4,8,12],pos=t=>100*(t+4)/16+'%';
const data=@@DATA@@;
let html='';
for(const [key,v] of Object.entries(data)){
 const d=v.delta;
 const tip=(100*d.low).toFixed(2)+' to +'+(100*d.high).toFixed(2)+' pp';
 const grid=ticks.map(t=>'<i class="'+(t===0?'zero':'')+'" style="left:'+pos(t)+'"></i>').join('');
 html+='<div class="row"><span>'+key+'</span><span>'+(v.random*100).toFixed(2)+'%</span><span>'+(v.selected*100).toFixed(2)+'%</span><strong>+'+(d.mean*100).toFixed(2)+'</strong>'+
 '<div class="gauge" role="img" aria-label="'+tip+'" title="'+tip+'" style="color:'+(key==='Qwen 7B'?'var(--point)':'var(--match)')+'">'+grid+
 '<b style="left:'+pos(d.low*100)+';width:'+10000*(d.high-d.low)/16+'%"></b><em style="left:'+pos(d.mean*100)+'"></em></div></div>';
}
$('effects').innerHTML=html+'<div class="row" style="height:22px"><div class="axis">'+ticks.map(t=>'<span style="left:'+pos(t)+'">'+(t>0?'+':'')+t+'</span>').join('')+'</div></div>';
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = json.loads((args.root/"report.json").read_text())
    data = {name:report[k]["primary"]["live"] for k,name in (("state","Qwen 7B"),("atlas","ZeroNN"))}
    body = PAGE.replace("@@DATA@@",json.dumps(data,separators=(",",":")))
    path = args.root/"comparison.html"
    if args.write:
        with path.open("x") as f:
            f.write(body)
    elif path.read_text() != body:
        raise SystemExit("Chart changed")
