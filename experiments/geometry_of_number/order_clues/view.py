"""Self-contained view. The raw-data replay separately verifies both source reports."""
import json
import sys
from .panel import OUT,LEVELS,sha,require


def payload():
    mean = json.loads((OUT/"scores/report.json").read_bytes())["mean"]
    extra = json.loads((OUT/"single.json").read_bytes())["mean"]
    items = []
    for budget in LEVELS:
        row = mean[f"transfer_{budget}"]
        split = extra[str(budget)]
        require(abs(row["forced"]-split["single"]-split["joint"])<1e-10,"Partition")
        items.append(dict(k=budget,split=[split[k] for k in ("single","joint","open")],
                          accuracy=[row[k] for k in ("additive","direct","fixed","live","reassigned","degree","control")],
                          stress=row["stress"],forced=row["forced"]))
    return items


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Riemann · Which comparisons are settled?</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#20313c);font:14px/1.45 var(--font-sans,system-ui)}
main{max-width:790px;margin:auto;--a:var(--chart-1,#267482);--b:var(--chart-2,#aa7320);--c:var(--chart-3,#6367c4);--line:var(--border,#d2d9de);--sub:var(--muted-foreground,#536370)}
p{margin:0 0 12px}h2{font-weight:650;font-size:15px;line-height:1.3;margin:16px 0 8px}small,.quiet{color:var(--sub);font-size:12px}
section{border-top:1px solid var(--line);margin-top:13px}
header,.labels,.row,nav{display:flex;align-items:center;gap:7px}
header{justify-content:space-between;flex-wrap:wrap;margin:10px 0}
nav{gap:4px}button{background:transparent;color:inherit;font:inherit;font-size:13px;border:1px solid var(--line);border-radius:8px;min-width:38px;padding:5px 9px;cursor:pointer}
button[aria-pressed=true]{background:var(--foreground,#20313c);color:var(--background,white);border-color:transparent}
button:focus-visible{outline:2px solid var(--a);outline-offset:2px}
.labels{justify-content:space-between;gap:4px;font-size:12px;color:var(--sub);margin-top:7px}
.labels div{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.dot{height:9px;width:9px;border-radius:50%}
#stripe{height:15px;display:flex;overflow:hidden;border-radius:4px}
.row{font-size:13px;line-height:1.3;min-height:27px}
.name{width:150px}.meter{height:10px;border-radius:3px;background:color-mix(in srgb,var(--line),transparent 60%);position:relative;flex:1}
.meter::after{content:'';position:absolute;left:50%;top:-3px;height:16px;border-left:1px dashed var(--sub)}
.fill{height:100%;border-radius:3px}
b{font-weight:600;font-variant-numeric:tabular-nums}
.row b{width:57px;text-align:right}
#caption{margin-top:9px;font-size:13px}.quiet{margin:7px 0 0}
@media(max-width:480px){.name{width:119px}.row{font-size:12px;gap:5px}.labels div{max-width:32%}.labels b{display:block;width:100%}.labels{align-items:start}.row b{width:51px}header{gap:5px}}
</style></head>
<body><main>
<p>The same multiplication table can fit opposite answers. Give the observer more clues about other quantities and see which answers become unavoidable.</p>
<small>Technical Details &amp; Receipts · PRELIMINARY / EXPLORATORY</small>
<header><strong>Order clues</strong><nav aria-label="Order clues"></nav></header>
<div aria-live="polite">
<h2 id="forced"></h2>
<div id="stripe" aria-hidden="true"></div><div class="labels"></div>
<p class="quiet">The split by clues needed is a follow-up analysis. It assumes positive scores that add when quantities multiply.</p>
<section><h2>Accuracy on comparisons that reverse</h2>
<div id="bars"></div>
<p class="quiet">The dashed mark is the 50% score for any unchanged answer across the paired worlds. Ties get half credit.</p>
</section>
<section><p id="caption"></p></section>
</div></main>
<script>
const data=PAYLOAD, find=q=>document.querySelector(q), pct=x=>(100*x).toFixed(2)+'%';
const names=['Additive rule','Direct relations','Fixed connections','Living connections','Reassigned','Role counts','Shuffled names'];
function paint(i){
 const d=data[i], colors=['var(--a)','var(--b)','var(--line)'];
 for(const [j,b] of [...find('nav').children].entries())b.setAttribute('aria-pressed',String(i===j));
 find('#forced').textContent=pct(d.forced)+' of answers forced by the rules and clues';
 find('#stripe').innerHTML=d.split.map((x,j)=>'<span style="width:'+x*100+'%;background:'+colors[j]+'"></span>').join('');
 find('.labels').innerHTML=d.split.map((x,j)=>'<div><i class="dot" style="background:'+colors[j]+'"></i>'+['One clue','Several clues','Still open'][j]+' <b>'+pct(x)+'</b></div>').join('');
 find('#bars').innerHTML=names.map((name,j)=>'<div class="row"><span class="name">'+name+'</span><div class="meter"><div class="fill" style="background:'+ (j===0?'var(--a)':j===3?'var(--c)': 'var(--sub)')+';width:'+100*d.accuracy[j]+'%"></div></div><b>'+pct(d.accuracy[j])+'</b></div>').join('');
 find('#caption').innerHTML='The additive estimate has <b>'+pct(d.stress)+'</b> relative error in the distances between all held-out pairs on the normalized log scale.';
}
data.forEach((d,i)=>{const b=document.createElement('button');b.textContent=d.k;b.onclick=()=>paint(i);find('nav').append(b)});
paint(data.length-1);
</script></body></html>
"""


if __name__=="__main__":
    html = PAGE.replace("PAYLOAD",json.dumps(payload(),separators=(",",":"),allow_nan=False))
    dest = OUT/"comparison.html"
    if "--write" in sys.argv:
        with dest.open("x") as f:
            f.write(html)
    require(html==dest.read_text(),"Changed chart")
    print(sha(dest))
