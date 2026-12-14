"""Regenerate a standalone, offline comparison from the two deterministic summaries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'results/molecular_2d_solvers'


def chart_data(root=ROOT):
    profile, solver = [json.loads((root / part / 'summary.json').read_bytes())['inputs']
                       for part in ('profile', 'solver')]
    out = {}
    for name, info in solver.items():
        tables = {}
        for m in ('128', '768'):
            rows = {}
            for source in (profile, solver):
                for key, row in source[name]['scores'].items():
                    pool, arm = key.split('/', 1)
                    if m != pool or arm in ('sparse', 'reverse_graph'):
                        continue
                    values = [round(100 * row[k], 6) for k in ('macro','weighted','retention')]
                    if arm in rows and rows[arm] != values:
                        raise ValueError('Direct scores disagree')
                    rows[arm] = values
            tables[m] = rows
        out[name] = dict(tables=tables, fits={k:[v.get('median_gradient'),
                         v['stops'].get('grad_tol',0)] for k,v in info['fits'].items()})
    return out


def render(root=ROOT):
    return PAGE.replace('RAW_DATA', json.dumps(chart_data(root), separators=(',',':')))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2D molecular geometry · M2D-03</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,CanvasText);--quiet:var(--muted-foreground,light-dark(#586471,#b4bbcc));--edge:var(--border,light-dark(#d9dfe4,#444d5e));--sea:light-dark(#00796d,#52d3bd);--indigo:light-dark(#5a56af,#bbb0ff);--slate:light-dark(#467697,#8bb9ea)}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font:13px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
h2{font-size:17px;letter-spacing:-.02em;margin:0 0 4px}
small,footer,.legend,.head{font-size:12px;color:var(--quiet)}
header,.controls,.switch{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
header{justify-content:space-between}
.controls{margin:12px 0}
select,button{border:1px solid var(--edge);color:var(--ink);border-radius:6px;background:transparent;padding:6px 8px;font:inherit;cursor:pointer}
option{background:Canvas;color:CanvasText}
[aria-pressed=true]{color:var(--sea);border-color:var(--sea);background:color-mix(in srgb,var(--sea) 8%,transparent);font-weight:600}
.row{display:grid;grid-template-columns:150px 1fr 62px 66px 54px;gap:9px;align-items:center;min-height:29px}
.row span:nth-child(n+3){text-align:right}
.head{border-bottom:1px solid var(--edge)}
.track{position:relative;background:color-mix(in srgb,var(--edge) 45%,transparent);height:11px;border-radius:2px}
.fill{background:var(--sea);height:100%;display:block;border-radius:2px}
.line{position:absolute;top:-4px;bottom:-4px;width:1.5px;background:var(--indigo)}
.row.ref{font-weight:600;color:var(--indigo)}
.ref .fill{background:var(--indigo)}
.alt .fill{background:var(--slate)}
.break{border-top:1px solid var(--edge);padding-top:4px;margin-top:3px}
.legend{margin-top:7px;border-top:1px solid var(--edge);padding-top:9px}
footer{margin-top:4px}
[hidden]{display:none}
@media(max-width:520px){
h2{font-size:15px}body{font-size:11px}small,.legend,footer,.head{font-size:10.5px}
.row{grid-template-columns:105px 1fr 43px 40px 33px;gap:4px;min-height:27px}
select,button{padding:5px 4px;font-size:11px}.controls,.switch{gap:4px}}
</style>
<header><h2>Which geometry preserves the vote?</h2><small>M2D-03 · Exploratory</small></header>
<small>1,011 molecules · 27 classes · 768 training structures · 128 dimensions</small>
<div class="controls">
<select id="input" aria-label="2D representation"><option value="e7c">E7c mix</option><option value="atom_pairs">Atom pairs</option></select>
<select id="count" aria-label="Label count"><option value="128">128 labels</option><option value="768">768 labels</option></select>
<select id="vote" aria-label="Vote rule"><option value="0">Unweighted</option><option value="1">Weighted</option></select>
<select id="budget" aria-label="Step cap"><option value="400">400 steps</option><option value="100">100 steps</option></select>
</div>
<div class="switch">
<button data-mode="angular">Direction</button><button data-mode="joint">Joint</button>
<button data-mode="radial">Radius</button><button data-mode="profile">Direct term</button>
<button data-mode="settle">Convergence</button>
</div>
<section aria-live="polite">
<div class="row head" id="head"></div>
<div id="rows"></div><div class="legend" id="legend"></div></section>
<footer>Each class has equal weight. The same development molecules appear in three draws. No fresh families were tested.</footer>
<script>
const data=RAW_DATA
const el=id=>document.getElementById(id)
const methods=[['capital05','Capital ½'],['capital1','Capital 1'],['lohe10','Lohe 10'],['lohe_trace','Lohe trace']]
const spectral=[['diffusion','Diffusion'],['whitening','Whitening'],['resolvent','Resolvent'],['burg','Burg']]
const profiles=[['profile','Profile'],['combined','Profile + direct'],['permuted','Permuted term']]
let mode='angular'
function draw(){
 const panel=data[el('input').value], n=el('count').value, vote=+el('vote').value, cap=el('budget').value
 const s=panel.tables[n], ref=s.direct[vote], conv=mode==='settle', prob=mode==='profile'
 el('budget').hidden=prob
 el('vote').hidden=el('count').hidden=conv
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)))
 const fields=conv?['Objective','Closer to tolerance →','Force','Met','Total']:['Readout','','Recall','Δ pp','Kept']
 el('head').innerHTML=fields.map(f=>'<span>'+f+'</span>').join('')
 const all=[]
 if(!conv) all.push(['direct','Direct 2D','ref'])
 if(prob) all.push(...profiles)
 else{
   for(const [key,label] of methods){
     all.push([key+'/gradient/'+cap,label+' · Grad','alt break'])
     all.push([key+'/lbfgs/'+cap,label+' · BFGS'])
   }
   if(!conv) spectral.forEach(([k,t],i)=>all.push([k,t,i===0?'break':'']))
 }
 const choice=key=>(prob||key==='direct')?s[key]:s[key+'/'+mode]
 const max=conv?1:Math.ceil(Math.max(...all.map(([k])=>choice(k)[vote]))/5)*5
 const mark=conv?6/7:ref/max
 el('rows').innerHTML=all.map(([key,title,style=''])=>{
   let width,a,b,c
   if(conv){
     const [g,k]=panel.fits[key]
     width=Math.min(1,Math.max(0,-Math.log10(g)/7))
     a=g.toExponential(1);b=String(k);c='15'
   }else{
     const x=choice(key), delta=x[vote]-ref
     width=x[vote]/max
     a=x[vote].toFixed(2)+'%'
     b=key==='direct'?'—':(delta>0?'+':'')+delta.toFixed(2)
     c=key==='direct'||vote?'—':x[2].toFixed(0)+'%'
   }
   return '<div class="row '+style+'"><span>'+title+'</span><div class="track"><i class="fill" style="width:'+100*width+'%"></i><i class="line" style="left:'+100*mark+'%"></i></div><span>'+a+'</span><span>'+b+'</span><span>'+c+'</span></div>'
 }).join('')
 el('legend').textContent=conv?'Longer bars indicate smaller median relative force on a log scale from 1 to 10⁻⁷. The line marks the 10⁻⁶ tolerance. Met counts converged fits.':('The line marks direct recall. Δ is the difference in percentage points.'+(vote?' Weighted voting uses historical tie handling.':' Kept is the share of the direct top ten retained.')+(prob?'':' Grad and BFGS denote gradient ascent and Riemannian L-BFGS.'))
}
document.querySelectorAll('select').forEach(x=>x.addEventListener('change',draw))
document.querySelectorAll('button').forEach(x=>x.addEventListener('click',()=>{mode=x.dataset.mode;draw()}))
draw()
</script></html>"""


if __name__ == '__main__':
    print(render())
