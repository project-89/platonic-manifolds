"""Generate an interactive paired comparison and all 48 real four-query blocks."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"results/molecular_2d_properties"


def bundle(root):
    panel = json.loads((root/"panel/panel.json").read_bytes())
    scores = root/"scores"
    report = json.loads((scores/"report.json").read_bytes())
    options = [
        ("qwen","Qwen2.5-7B"), ("atlas","ZeroNN"), ("fixed_qwen","Fixed edges → Qwen"),
        ("fp_qwen","ECFP4 → Qwen"), ("descriptors_qwen","Descriptors → Qwen"),
        ("counts","Token counts"), ("gaussian0","Random tokens · 1")]
    result = {}
    for k,title in options:
        metrics = report["maps"][k]
        rows = []
        for task in ("within_accuracy","cross_accuracy"):
            view = metrics[task]
            rows.append([view["real"],view["restricted"]["shuffled"],view["uniform"]["shuffled"]])
        with np.load(scores/(k+".npz")) as fit:
            result[k] = dict(title=title,accuracy=rows,draws=view["draws"], scores=fit["scores"][0].tolist())
    return dict(options=result, texts=[r["text"] for r in panel["rows"][panel["references"]:]])


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Matching a molecule to an anonymous description</title>
<style>
:root{--ink:var(--foreground,#1b2532);--mut:color-mix(in srgb,var(--ink) 74%,transparent);--edge:var(--border,#dce2e6);--one:var(--chart-1,#3566cf);--two:var(--chart-2,#078469)}
*{box-sizing:border-box}
body{margin:0;font:14px/1.42 var(--font-sans,system-ui,sans-serif);color:var(--ink);font-variant-numeric:tabular-nums}
header,.flex,.nav{display:flex;align-items:center;justify-content:space-between;gap:7px;flex-wrap:wrap}
button,select{font:inherit;font-size:13px;padding:5px 8px;border:1px solid var(--edge);border-radius:var(--radius,6px);color:inherit;background:transparent;cursor:pointer}
option{background:var(--background,#fff);color:var(--ink)}
p{font-size:12px;color:var(--mut);margin:6px 0 9px}
.line{display:grid;grid-template-columns:1fr minmax(125px,1.4fr) minmax(125px,1.4fr);gap:14px;align-items:center;font-size:13px;min-height:34px}
.heading{font-size:12px;font-weight:600;line-height:1.3}
.bar{display:grid;grid-template-columns:auto 54px;align-items:center;gap:6px;text-align:right}
.track{height:11px;border-radius:2px;background:color-mix(in srgb,var(--ink) 8%,transparent);position:relative}
.track::after{content:"";position:absolute;left:50%;height:17px;top:-3px;width:1px;background:var(--mut)}
.fill{height:11px;border-radius:2px}
.bar:first-of-type .fill{background:var(--one)}
.nav{justify-content:flex-start;font-size:12px}
hr{margin:14px 0;border:0;border-top:1px solid var(--edge)}
button.pick{display:block;text-align:left;width:100%;margin:4px 0;display:grid;grid-template-columns:24px 1fr 73px;align-items:center;min-height:34px}
.pick[aria-pressed=true]{border-color:var(--one);background:color-mix(in srgb,var(--one) 9%,transparent)}
.val{text-align:right;font-variant-numeric:tabular-nums}
.small{color:var(--mut);font-size:12px}
#verdict{font-size:13px;min-height:18px}
@media(max-width:480px){.line{grid-template-columns:1fr 1fr;gap:7px}.line .label{grid-column:1/-1}.line:not(.heading){margin:10px 0}.heading .label{display:none}.bar{font-size:12px;grid-template-columns:auto 48px}.pick{font-size:12px}}
</style></head>
<body><header><b>Which description fits the molecule?</b><select id="method" aria-label="Representation"></select></header>
<p>192 held-out molecules · 96 paired references · 50% chance</p>
<div class="line heading"><span class="label">Reference pairing</span><span>Same physical state</span><span>Different states</span></div>
<div id="results"></div><p id="foot"></p>
<hr>
<div class="flex"><b>Explore a test group</b><div class="nav"><button id="prev" aria-label="Previous group">←</button><span id="index"></span><button id="next" aria-label="Next group">→</button></div></div>
<p>Choose a query by its true description. Only the molecule’s structure went into its prediction. Each row shows the cosine score for one candidate.</p>
<div id="items"></div><div id="verdict" aria-live="polite"></div>
<p class="small">Preliminary / exploratory · Each comparison has two choices. Both cross-state alternatives are tested separately. Higher scores win.</p>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id), options=data.options;
for(const [k,a] of Object.entries(options))el('method').add(new Option(a.title,k));
let group=0,query=0;
function draw(){
 const a=options[el('method').value],s=a.scores[group][query];
 el('results').innerHTML=['Correct','Within-state shuffle','Unrestricted shuffle'].map((label,i)=>
  '<div class="line"><span class="label">'+label+'</span>'+a.accuracy.map((v,k)=>
  '<div class="bar"><div class="track"><div class="fill" style="background:var(--'+(k?'two':'one')+');width:'+v[i]*100+'%"></div></div><span>'+(v[i]*100).toFixed(2)+'%</span></div>').join('')+'</div>').join('');
 el('foot').textContent='The first shuffle keeps each reference in its own state. The second mixes liquids and solids. Each control averages '+a.draws+' maps. The vertical tick marks chance.';
 el('index').textContent='Group '+(group+1)+' of '+a.scores.length;
 el('items').innerHTML='';
 for(let i=0;i<4;i++){
  const button=document.createElement('button');button.className='pick';
  button.setAttribute('aria-pressed',i===query);button.onclick=()=>{query=i;draw();el('items').children[i].focus()};
  const label=document.createElement('span'),text=document.createElement('span'),value=document.createElement('span');
  label.textContent=String.fromCharCode(65+i);text.textContent=data.texts[group*4+i];value.textContent=s[i].toFixed(4);value.className='val';
  button.append(label,text,value);el('items').append(button)
 }
 const hit=i=>Math.abs(s[query]-s[i])<=1e-10?.5:Number(s[query]>s[i]);
 const within=hit(query^1), other=query<2?2:0;
 el('verdict').textContent='Same state · '+(within===1?'correct':within===0?'incorrect':'tie')+'     /     Different states · '+(hit(other)+hit(other+1))+' of 2';
}
for(const [name,k] of [['prev',-1],['next',1]])el(name).onclick=()=>{const n=data.texts.length/4;group=(group+k+n)%n;draw()};
el('method').onchange=draw;draw();
</script></body></html>
"""


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = PAGE.replace("DATA_HERE",json.dumps(bundle(ROOT),allow_nan=False,separators=(",",":")))
    path = ROOT/"comparison.html"
    if args.write:
        with path.open("x") as out:
            out.write(body)
    if path.read_text()!=body:
        raise ValueError("Chart mismatch")
    print("Chart verified")
