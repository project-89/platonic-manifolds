"""Offline, interactive readout of the locked M2D-L1 summary."""
import json
from pathlib import Path
import sys

PAGE = """<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Molecular geometry and language · M2D-L1</title>
<style>
:root{color-scheme:light dark;--ink:light-dark(#182431,#eff3fa);--low:light-dark(#526272,#b2bbc7);--hair:light-dark(#d9dfe4,#43505b);--teal:light-dark(#008779,#34d4bd);--blue:light-dark(#4a74ba,#8db5ff)}
body{color:var(--ink);font:15px/1.5 system-ui;margin:28px auto;padding:0 16px;max-width:810px}
h1{font-size:clamp(22px,4vw,31px);line-height:1.15;letter-spacing:-.035em;margin:8px 0 10px}
header{font-size:12px;color:var(--low);font-weight:600;letter-spacing:.06em}h2{font-size:16px;margin:20px 0 8px}
p,footer{font-size:13px;color:var(--low);margin:8px 0}label{display:grid;gap:5px;font-size:12px;color:var(--low)}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:18px 0}
select{padding:7px 6px;border:1px solid var(--hair);border-radius:7px;color:var(--ink);background:Canvas;font:14px system-ui}
table{width:100%;border-spacing:3px;font-variant-numeric:tabular-nums;text-align:center;font-size:14px}
td,th{padding:7px 2px;border-radius:5px}th{color:var(--low);font-size:12px}th:first-child{text-align:left}
.route{display:grid;grid-template-columns:174px auto 62px;gap:8px;align-items:center;font-variant-numeric:tabular-nums;font-size:13px;padding:5px 0}
.track{height:10px;border-radius:2px;background:color-mix(in srgb,var(--low) 10%,transparent)}.bar{height:100%;background:var(--teal);border-radius:2px}
.route strong{text-align:right}hr{border:0;border-top:1px solid var(--hair);margin:20px 0}
@media(max-width:540px){td,th{font-size:11px;padding:6px 1px}.route{grid-template-columns:134px auto 52px;font-size:12px}select{font-size:13px}body{padding:0 9px}}
</style></head><body>
<header>M2D-L1 &nbsp; / &nbsp; PRELIMINARY · EXPLORATORY</header>
<h1>Which molecular geometry aligns with language?</h1>
<p>Five structure-grouped folds · Three training draws · 1,011 drugs · No model edits</p>
<div class="controls">
<label>Language target<select id="target">
<option value="q10">Qwen2.5-1.5B · layer 10</option><option value="q14">Qwen2.5-1.5B · layer 14</option>
<option value="bio">BioMedBERT · name</option><option value="1b_768">ZeroNN · spectral name</option>
<option value="cc512">ZeroNN · Capital name</option><option value="random">Random token name</option>
<option value="via_q10">Via ZeroNN → Qwen 10</option><option value="via_q14">Via ZeroNN → Qwen 14</option>
<option value="via_bio">Via ZeroNN → BioMedBERT</option>
<option value="mech">ZeroNN · mechanism</option><option value="mech_random">Random token mechanism</option>
</select></label>
<label>Score<select id="measure"><option value="top10">Top-10 retrieval</option>
<option value="top1">Top-1 retrieval</option><option value="pair">Within-class match</option></select></label>
<label>Training pairs &amp; rotation<select id="fit"><option value="all">N pairs · up to D</option>
<option value="fixed">128 pairs · 16D</option><option value="pairs">N pairs · 16D</option>
<option value="wide">128 pairs · up to 64D</option></select></label>
</div>
<section aria-live="polite"><h2>Live Capital query · graph size × molecular dimensions</h2>
<table id="matrix"></table><p id="guide"></p>
<h2>Methods on 768 structures · 768 paired candidates</h2>
<p>Matched evaluation at 256 molecular dimensions and a requested rotation width of 256. The profile controls start with 768 features.</p>
<div id="routes"></div><p id="comment"></p></section><hr>
<footer>All scores average the three draws. Repeated pairs overlap. Shading spans the current grid range. Bar lengths use a 0–100% scale.
Changing the number of pairs or rotation width changes the target PCA coordinates as well. A frozen model supplies the target, never the molecular graph.</footer>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(2)+'%';
function draw(){
const t=el('target').value, mech=t.startsWith('mech'), m=el('measure'), fit=el('fit').value;
if(mech)m.value='pair'; m.disabled=mech;
const metric=m.value, widths=[16,32,64,128,256], sizes=[128,256,512,768];
let grid=sizes.map(n=>widths.map(d=>{
const p=(fit==='all'||fit==='pairs')?n:128,r=(fit==='fixed'||fit==='pairs')?16:Math.min(d,p/2);
return data[['live',n,d,p,r,t].join('/')][metric]}));
let lo=Math.min(...grid.flat()),hi=Math.max(...grid.flat());
el('matrix').innerHTML='<tr><th>N / D</th>'+widths.map(d=>'<th>'+d+'</th>').join('')+'</tr>'+
grid.map((row,i)=>'<tr><th>'+sizes[i]+'</th>'+row.map(x=>'<td style="background:color-mix(in srgb,var(--teal) '+(5+33*(x-lo)/(hi-lo||1))+'%,transparent)">'+pct(x)+'</td>').join('')+'</tr>').join('');
el('guide').textContent=mech?'910 rows with masked descriptions. Match differing phrase sets within class. Fit on covered training rows only, up to 64 dimensions.':(metric==='pair'?'5,752 overlapping same-class pairs. A tie earns half credit.':'Each query retrieves its own target among 202–203 candidates. Random ranking averages '+(metric==='top1'?'0.49%.':'4.95%.'))+' Variable rotation widths are capped at half the paired examples.';
let methods=[['Live query','live',256],['Frozen query','fixed',256],['Legacy Lohe','lohe',256],['Nyström','nystrom',256],['Dense similarity','dense',768],['Sparse similarity','sparse',768],['Spelling only','spelling',768]];
el('routes').innerHTML=methods.map(([label,tag,d])=>{
let s=data[[tag,768,d,768,256,t].join('/')][metric];
return '<div class="route"><span>'+label+'</span><div class="track"><div class="bar" style="width:'+s*100+'%;background:var(--'+(tag==='live'?'teal':'blue')+')"></div></div><strong>'+pct(s)+'</strong></div>'}).join('');
el('comment').textContent=mech?'Mechanism projections use at most 64 dimensions. Drug names were masked in curated descriptions, which can share text and target labels.':'The spelling control sees the held-out drug name. The structural methods receive its 2D graph only.';
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw();
</script></body></html>"""


def render(summary):
    cells = json.loads(Path(summary).read_bytes())["cells"]
    data = {k: {m: round(row[m], 8) for m in ("pair", "top1", "top10") if m in row}
            for k, row in cells.items() if not k.startswith("text/")}
    return PAGE.replace("PAYLOAD", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    print(render(sys.argv[1]))
