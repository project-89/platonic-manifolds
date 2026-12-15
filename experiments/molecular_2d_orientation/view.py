"""Self-contained planned contrasts, rendered from the verified I5E summary."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"results/molecular_2d_orientation"


def page():
    report = json.loads((ROOT/"report.json").read_bytes())
    post = json.loads((ROOT/"alternatives/summary.json").read_bytes())["results"]
    panels = {}
    for panel in ("same","different","post_same","post_different"):
        panels[panel] = []
        for space in ("state","atlas"):
            for mode in ("raw","calibrated","full"):
                if panel.startswith("post_"):
                    result = {k:v[panel[5:]] for k,v in post[space+"_"+mode].items()}
                else:
                    result = report[panel][space][mode]
                scale = report["calibration"][space]["scale"]
                title = {"raw":"No subtraction","calibrated":f"Calibrated · {scale:.2f}×",
                         "full":"Full · 1.00×"}[mode]
                record = {"space":space,"title":title}
                for key in ("margin","accuracy"):
                    row = result[key]
                    record[key] = [row["matched"],row["shuffled"],row["delta"]]
                    if panel=="same":
                        record[key] += [row["interval"][k] for k in ("low","high")]
                panels[panel].append(record)
    return PAGE.replace("DATA_HERE",json.dumps(panels,allow_nan=False))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Molecular orientation at 96 correspondences</title>
<style>
:root{--ink:var(--foreground,#19252f);--line:var(--border,#cfd8de);--mut:color-mix(in srgb,var(--ink) 72%,transparent);--q:var(--chart-1,#2862bb);--z:var(--chart-2,#087f73)}
*{box-sizing:border-box}
body{font:14px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums;color:var(--ink);margin:0}
header,.switch{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
button,select{font:inherit;font-size:12px;color:inherit;border:1px solid var(--line);border-radius:var(--radius,6px);padding:5px 8px;background:transparent;cursor:pointer}
button[aria-pressed=true]{color:var(--background,#fff);background:var(--ink);border-color:transparent}
option{background:var(--background,#fff);color:var(--ink)}
p{font-size:12px;color:var(--mut);margin:7px 0}
.grid{display:grid;grid-template-columns:minmax(130px,1fr) 127px minmax(140px,2fr) 68px;align-items:center;column-gap:9px}
.head,.axis{font-size:11px;color:var(--mut)}
.axis{display:flex;justify-content:space-between}
.row{border-bottom:1px solid var(--line);font-size:13px;min-height:38px}
.track{height:37px;position:relative;background:linear-gradient(90deg,transparent calc(50% - .5px),var(--mut) calc(50% - .5px),var(--mut) calc(50% + .5px),transparent calc(50% + .5px))}
.dot{position:absolute;top:14px;height:10px;width:10px;transform:translateX(-50%);border-radius:50%;background:currentColor}
.band{position:absolute;top:14px;height:10px;border-inline:1px solid currentColor;background:linear-gradient(transparent 4px,currentColor 4px,currentColor 6px,transparent 6px)}
.num{text-align:right;white-space:nowrap}.change{text-align:right;font-weight:600}
h3{font-size:13px;margin:10px 0 1px}
.primary{font-size:11px;font-weight:400;color:var(--mut);margin-left:6px}
@media(max-width:560px){
.grid{grid-template-columns:1fr 75px}.row{padding-top:6px}.row .num{justify-self:end}
.track{height:34px}.head,.empty{display:none}.row .name{max-width:calc(100vw - 159px)}}
</style></head><body>
<header><b>96 fixed molecular anchors</b><select aria-label="Panel" id="panel">
<option value="same">195 same-stem pairs</option>
<option value="different">386 different-stem pairs</option>
<option value="post_same">376 fixed · Same stem</option>
<option value="post_different">376 fixed · Other stems</option></select>
<div class="switch"><button data-key="margin" aria-pressed="true">Margin</button>
<button data-key="accuracy" aria-pressed="false">Accuracy</button></div></header>
<p id="guide"></p>
<div class="grid head"><span>Spelling adjustment</span><span class="num">Real / Shuffled</span>
<span style="text-align:center">Real minus shuffled</span><span></span></div>
<div id="chart" aria-live="polite"></div>
<div class="grid"><span class="empty"></span><span class="empty"></span><div class="axis" id="axis"></div><span></span></div>
<p id="note"></p>
<p>Preliminary / exploratory · Positive differences favor the real pairing. Calibration uses four folds of reference names. Full subtraction uses the mean reference length.</p>
<script>
const panels=DATA_HERE;
const el=id=>document.getElementById(id);
let key='margin';
function draw(){
 const same=el('panel').value==='same',rows=panels[el('panel').value],acc=key==='accuracy';
 const fixed=el('panel').value.startsWith('post_');
 const f=acc?100:1, digits=acc?2:4;
 const fmt=v=>(f*v).toFixed(digits).replace('-','−');
 const shared=fixed?[...panels.post_same,...panels.post_different]:rows;
 const span=Math.max(...shared.flatMap(r=>r[key].slice(2).map(Math.abs)));
 const unit=acc ? .01 : .001;
 const limit=Math.max(unit,Math.ceil(span*1.06/unit)*unit);
 const x=v=>50+50*v/limit;
 const txt=v=>fmt(v)+(acc?'%':'');
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.key===key));
 el('guide').textContent='Real name pairings / mean of 999 shuffles. '+(acc?
 'Accuracy counts both queries per pair. Chance is 50%. Changes are in percentage points.':
 'Margin is the average score for the correct name minus the alternative.');
 let html='';
 rows.forEach((r,i)=>{
  const [v,w,d,lo,hi]=r[key];
  const color=r.space==='state'?'var(--q)':'var(--z)';
  const ci=same?'95% interval ['+fmt(lo)+', '+fmt(hi)+']':'';
  if(i%3===0)html+='<h3>'+(i===0?'Qwen2.5-7B':'ZeroNN · 1,024D')+
   (i===0&&same&&!acc?'<span class="primary">Full subtraction is the primary test</span>':'')+'</h3>';
  html+='<div class="grid row"><span class="name">'+r.title+'</span><span class="num">'+txt(v)+' / '+txt(w)+'</span>'+
  '<div class="track" style="color:'+color+'" title="'+ci+'" aria-label="'+ci+'">'+
  (same?'<i class="band" style="left:'+x(lo)+'%;width:'+(x(hi)-x(lo))+'%"></i>':'')+
  '<i class="dot" style="left:'+x(d)+'%"></i></div><span class="change" style="color:'+color+'">'+(d>0?'+':'')+fmt(d)+'</span></div>';
 });
 el('chart').innerHTML=html;
 el('axis').innerHTML='<span>−'+(f*limit).toFixed(acc?0:3)+'</span><span>0</span><span>+'+(f*limit).toFixed(acc?0:3)+'</span>';
 el('note').textContent=same?'Bars give paired 95% bootstrap intervals across 149 naming stems.':
 fixed?'Post hoc · The same 376 queries face one same-stem rival or two different-stem rivals separately. Each round uses the same name pool.':
 'This separate panel matches both token counts. Differences are descriptive and have no interval.';
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{key=b.dataset.key;draw()});
el('panel').onchange=draw;draw();
</script></body></html>
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = page()
    dest = ROOT/"comparison.html"
    if args.write:
        with dest.open("x") as stream:
            stream.write(body)
    if dest.read_text() != body:
        raise ValueError("Chart mismatch")
    print("Reproduced figure")
