"""Interactive comparison of locked tests and subsequent wording sensitivity."""
import argparse
import json
from .panel import HERE,prior,digest


def bundle():
    report = json.loads((HERE/"scores/report.json").read_bytes())
    grid = json.loads((HERE/"wording/report.json").read_bytes())
    text = []
    for path in (prior.HERE/"panel/texts.json",HERE/"texts.json"):
        text.extend(r["text"] for r in json.loads(path.read_bytes())["rows"] if r["band"]==2)
    models = {}
    for name in ("qwen","atlas"):
        stats = report["panels"]["henry"]["arms"][name]
        models[name] = dict(grid=grid[name],locked={key:{k:stats[key][k] for k in
              ("accuracy","raw_credit","tail","gain")} for key in ("AB","BA","CD","DC")})
    return dict(phrases=text,models=models,source=digest(HERE/"scores/report.json"))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hydration after matching logP</title>
<style>
:root{font-family:var(--font-sans,system-ui);--sub:var(--muted-foreground,GrayText);--ink:var(--foreground,CanvasText);--rule:var(--border,#8885);--a:var(--chart-1,#327ec6);--b:var(--chart-2,#c48138);--round:var(--radius,9px)}
body{margin:0;color:var(--ink);font-size:14px;line-height:1.4;font-variant-numeric:tabular-nums}
h2{font-weight:620;letter-spacing:-.025em;font-size:20px;line-height:1.24;margin:4px 0}
p{margin:5px 0}.muted,small{color:var(--sub);font-size:12px}small{letter-spacing:.065em;text-transform:uppercase;font-weight:550;font-size:11px}
.head{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;margin:6px 0 8px}
select{padding:5px 8px;font:inherit;font-size:13px;color:inherit;background:var(--background,Canvas);border-radius:8px;border:1px solid var(--rule)}
.line{display:grid;grid-template-columns:54px 1fr 63px 57px 72px 55px;align-items:center;min-height:31px;font-size:13px;gap:6px}
.line>:nth-child(n+3){text-align:right}.legend{font-size:11px;color:var(--sub);min-height:23px}
.track{position:relative;border-radius:3px;height:13px;background:color-mix(in srgb,var(--ink) 6%,transparent)}
.track:after{content:'';position:absolute;left:50%;top:-3px;bottom:-3px;border-left:1px dashed var(--ink);opacity:.7}
.fill{height:100%;border-radius:3px;background:var(--a)}.alt{background:var(--b)}
.sep{border-top:1px solid var(--rule);margin:12px 0 10px;padding-top:10px}
.compare{display:grid;grid-template-columns:1fr 1.1fr;gap:16px;align-items:center}
.mat{display:grid;grid-template-columns:46px repeat(4,minmax(0,1fr));gap:4px;align-items:center;text-align:center;font-size:12px}
button{color:inherit;border:1px solid transparent;border-radius:6px;height:32px;cursor:pointer;font:inherit;font-weight:590}
button[aria-pressed=true]{border-color:var(--ink);box-shadow:inset 0 0 0 .7px var(--ink)}
button:hover{border-color:var(--ink)}
#detail{padding:13px 16px;background:color-mix(in srgb,var(--ink) 4%,transparent);border-radius:var(--round);font-size:13px}
#detail p{margin:7px 0}#detail b{font-weight:610}
#detail strong{font-size:15px}.note{margin-top:9px}
@media(max-width:520px){.compare{grid-template-columns:1fr;gap:10px}.line{font-size:12px;grid-template-columns:41px 1fr 41px 35px 53px 36px;gap:4px}.legend{font-size:10px}h2{font-size:18px}body{font-size:13px}.mat{grid-template-columns:44px repeat(4,1fr)}.head{gap:3px}}
</style>
<small>I5H · Preliminary / exploratory</small>
<h2>When size and logP are closely matched</h2>
<p>19 new pairs · Two favorable transfers per pair · Same 96 reference molecules</p>
<div class="head"><b>Planned wording swaps</b><select id="model" aria-label="Language representation"><option value="qwen">Qwen2.5-7B</option><option value="atlas">ZeroNN · 1,024D</option></select></div>
<div class="line legend"><span>Fit → test</span><span>Balanced accuracy</span><span>Rate</span><span>Right</span><span>Δ margin</span><span>Tail</span></div>
<div id="bars"></div>
<p class="muted">The dashed line marks 50%. Rates balance logP order. Counts are unweighted. The tail is the fraction of fits with at least the observed margin, including the real fit and 999 swaps.</p>
<div class="sep"><b>What changes with the phrasing?</b> <span class="muted">Exploratory · select a cell</span></div>
<div class="compare"><div class="mat" id="matrix"></div><div id="detail" aria-live="polite"></div></div>
<p class="muted note">Rows give the reference wording and columns the test wording. The examples describe the same energy range, −4 to below −2 kcal/mol. Each cell counts correct assignments out of 19.</p>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id), keys='ABCD';
let selected='AB';
function draw(){
 const m=data.models[el('model').value],g=m.grid;
 el('bars').innerHTML=Object.entries(m.locked).map(([r,v],i)=>{
 let rate=(100*v.accuracy).toFixed(1)+'%';
 return '<div class="line"><b>'+r[0]+' → '+r[1]+'</b><div class="track"><div class="fill '+(i>=2?'alt':'')+'" style="width:'+rate+'"></div></div><b>'+rate+'</b><span>'+v.raw_credit+'/19</span><span>'+(v.gain>0?'+':'')+v.gain.toFixed(4)+'</span><span>'+v.tail.toFixed(3)+'</span></div>';
 }).join('');
 const mat=el('matrix');mat.replaceChildren();
 for(let x of ['Fit ↓',...keys]){const h=document.createElement('b');h.textContent=x;mat.append(h)}
 for(let i=0;i<4;i++){
  const h=document.createElement('b');h.textContent=keys[i];mat.append(h);
  for(let j=0;j<4;j++){
   const r=keys[i]+keys[j],v=g.correct[i][j],b=document.createElement('button');
   b.textContent=v;b.setAttribute('aria-label',keys[i]+' to '+keys[j]+', '+v+' correct of 19');
   b.style.background='color-mix(in srgb,var(--'+(v>=10?'a':'b')+') '+(5+Math.abs(v-9.5)*4)+'%,transparent)';
   b.dataset.route=r;b.onclick=()=>{selected=r;detail()};mat.append(b);
  }
 }
 detail();
}
function detail(){
 const i=keys.indexOf(selected[0]),j=keys.indexOf(selected[1]),g=data.models[el('model').value].grid;
 for(const b of document.querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.route===selected));
 el('detail').innerHTML='<strong>'+keys[i]+' → '+keys[j]+' · '+g.correct[i][j]+' of 19</strong><p><b>Fit</b> · '+data.phrases[i]+'</p><p><b>Test</b> · '+data.phrases[j]+'</p><span class="muted">'+(100*g.accuracy[i][j]).toFixed(1)+'% balanced accuracy</span>';
}
el('model').onchange=draw;draw();
</script></html>
"""


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    dest = HERE/"comparison.html"
    html = PAGE.replace("DATA_HERE",json.dumps(bundle(),allow_nan=False,separators=(",",":")))
    if args.write:
        with dest.open("x") as out:
            out.write(html)
    if dest.read_text()!=html:
        raise ValueError("Chart changed")
    print("Verified",digest(dest))
