"""Build the self-contained I5B comparison from raw-score summaries."""
import argparse
import json
from pathlib import Path


def chart_data(report):
    data = {}
    for group,g in report["groups"].items():
        curves = {}
        for name,summary in g["selected"].items():
            if name == "full_768":
                continue
            n = name.split("_")[1]
            rand = g["random"][n]["means"]
            curves[name] = {k:[rand[k],summary["means"][k],v["low"],v["high"]]
                            for k,v in summary["vs_random"].items()}
        curves["stability_96"] = {}
        for k,v in g["stability"].items():
            rand = g["random"]["96"]["means"][k]
            d = v["vs_random"]
            curves["stability_96"][k] = [rand,rand+d["mean"],d["low"],d["high"]]
        data[group] = curves
    return data


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coverage and retrieval at a fixed reference budget</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#172333);font:14px/1.38 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
header,section .head,.row,.axis{display:grid;grid-template-columns:1.35fr .77fr .82fr .74fr 2.7fr;align-items:center;gap:8px}
header{grid-template-columns:auto 1fr auto;gap:8px;margin-bottom:9px}
label,.head,.axis,footer,.note{color:var(--muted-foreground,#58677a);font-size:12px}
select{font:inherit;font-size:13px;color:var(--foreground,#172333);background:var(--card,#fff);border:1px solid var(--border,#c9d0da);border-radius:var(--radius,7px);padding:6px 8px;min-width:0;max-width:100%}
header label{font-size:13px;font-weight:550}
section{margin:12px 0 6px}
h2{font-size:14px;line-height:1.5;margin:0 0 7px}h2 span{font-size:12px;color:var(--muted-foreground,#58677a);font-weight:400}
.head,.row,.axis{text-align:right}
.head>:first-child,.row>:first-child{text-align:left}
.head>:last-child{text-align:center}
.row{height:34px;font-size:13px;border-bottom:1px solid var(--border,#e2e8ed)}
.row strong{font-weight:620}
.gauge{position:relative;height:31px;margin:0 9px}
.gauge i,.gauge b,.gauge em{position:absolute;display:block}
.gauge i{height:31px;border-left:1px dashed var(--border,#dae0e8)}
.gauge i.zero{border-left:1px solid var(--muted-foreground,#718096)}
.gauge b{height:3px;top:14px;border-radius:3px;background:currentColor}
.gauge em{width:10px;height:10px;border-radius:50%;top:10.5px;background:currentColor;transform:translateX(-50%)}
.axis{height:20px;font-size:11px}.scale{grid-column:5;position:relative;height:20px;margin:0 9px}
.scale span{position:absolute;transform:translateX(-50%);top:2px}
footer{line-height:1.45;margin-top:10px}footer strong{color:var(--foreground,#172333);font-weight:600}
.note{margin:3px 0 10px}
@media(max-width:540px){
 header{grid-template-columns:1fr auto}header label{display:none}
 section .head,.row,.axis{grid-template-columns:1fr .65fr .75fr .7fr;gap:4px}
 .row{height:55px;padding-top:5px}.head>:last-child{display:none}
 .gauge,.scale{grid-column:1/-1; margin:0 13px}.axis{height:22px}
}
</style></head><body>
<header><label for="policy">Reference selection</label>
<select id="policy" aria-label="Reference selection">
<option value="exchange">Optimized span</option><option value="stability">24 smaller pools</option>
<option value="span">Greedy span</option><option value="volume">Regularized volume</option>
<option value="local">Nearest cosine</option><option value="ecfp">Nearest fingerprint</option>
</select><select id="size" aria-label="Number of paired references"></select></header>
<div class="note" id="note"></div>
<main id="chart" aria-live="polite"></main>
<footer><strong>PRELIMINARY / EXPLORATORY</strong> · The dot shows the difference in percentage points. The line gives a paired 95% descriptive interval across matched groups. Zero means a tie. Coverage measures the fraction of molecular squared length retained. Name-state retrieval has three choices and 33.33% chance.</footer>
<script>
const data = @@DATA@@;
const policy=document.querySelector('#policy'),size=document.querySelector('#size');
const fmt=n=>(n<0?'−':n>0?'+':'')+Math.abs(n).toFixed(2);
const fields=[['energy','Coverage','var(--chart-2,#008577)'],['state','Qwen 7B','var(--chart-1,#2667be)'],['atlas','ZeroNN','var(--chart-4,#9260bd)']];
const groups=[['stem','Matched by naming stem','822 drugs · primary'],['atc','Matched by therapeutic class','81 drugs · exploratory']];
function draw(){
 const id=policy.value+'_'+size.value;
 const bounds=groups.flatMap(([g])=>fields.flatMap(([k])=>data[g][id][k].slice(2))).map(n=>n*100);
 const lo=Math.min(-5,5*Math.floor(Math.min(...bounds)/5)),hi=Math.max(5,5*Math.ceil(Math.max(...bounds)/5));
 const pos=n=>100*(n-lo)/(hi-lo)+'%';
 let ticks=[];
 for(let t=lo;t<=hi;t+=5)ticks.push(t);
 document.querySelector('#note').textContent=policy.value==='stability'?
 'Select 96 of 576 structures in each of 24 overlapping pools. Compare with a random 96 from the same pool.':
 'Select '+size.value+' of 768 structures. Compare with the mean of 24 random sets of the same size.';
 let html='';
 for(const [g,name,detail] of groups){
  html+='<section><h2>'+name+' <span> · '+detail+'</span></h2><div class="head"><div>Measure</div><div>Random</div><div>Selected</div><div>Δ pp</div><div>Selected − random</div></div>';
  for(const [k,label,color] of fields){
   const [r,s,l,h]=data[g][id][k].map(n=>100*n);
   const tip=label+' · '+fmt(s-r)+' pp, interval '+fmt(l)+' to '+fmt(h);
   const grid=ticks.map(t=>'<i class="'+(t===0?'zero':'')+'" style="left:'+pos(t)+'"></i>').join('');
   html+='<div class="row"><div>'+label+'</div><div>'+r.toFixed(2)+'%</div><div>'+s.toFixed(2)+'%</div><strong>'+fmt(s-r)+'</strong><div role="img" class="gauge" aria-label="'+tip+'" title="'+tip+'" style="color:'+color+'">'+grid+
   '<b style="left:'+pos(l)+';width:'+100*(h-l)/(hi-lo)+'%"></b><em style="left:'+pos(s-r)+'"></em></div></div>';
  }
  html+='<div class="axis"><div class="scale">'+ticks.map(t=>'<span style="left:'+pos(t)+'">'+(t>0?'+':'')+t+'</span>').join('')+'</div></div></section>';
 }
 document.querySelector('#chart').innerHTML=html;
}
function update(){
 const old=size.value||'96';
 const sizes=Object.keys(data.stem).filter(k=>k.startsWith(policy.value+'_')).map(k=>k.split('_')[1]);
 size.innerHTML=sizes.map(n=>'<option value="'+n+'">'+n+(n==='1'?' pair':' pairs')+'</option>').join('');
 size.value=sizes.includes(old)?old:'96';size.disabled=sizes.length===1;draw();
}
policy.onchange=update;size.onchange=draw;update();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = json.loads((args.root/"report.json").read_text())
    body = PAGE.replace("@@DATA@@",json.dumps(chart_data(report),separators=(",",":")))
    path = args.root/"comparison.html"
    if args.write:
        with path.open("x") as f:
            f.write(body)
    elif path.read_text() != body:
        raise SystemExit("Comparison changed")
