"""Offline comparison of the sealed M3D-15 forecasts with held-out bends."""

import json

from .adapter import digest, require
from .native_run import check, encode
from .offset_run import OUT, read
from .offset_score import PRIMARY, UNCAL, SIMPLE, CONTROLS

METHODS = (UNCAL, PRIMARY, *SIMPLE, *CONTROLS, "paired/live/cal", "paired/direct/cal", "rotate1", "rotate2", "rotate3")


def render():
    check(OUT)
    s = json.loads((OUT/"summary.json").read_bytes())
    forecasts = read("forecasts")["predictions"]
    data = {}
    for level in ("large", "fixed_length", "small"):
        row = s[level]
        views = {}
        for lib, v in row["libraries"].items():
            pred = forecasts["small" if level == "small" else "large"][lib]
            def trace(method):
                r = v["overall"][method]
                mid = pred["p0"]["response/live"] if method == UNCAL else row["b0"]
                return dict(change=v["pairs"][method]["change"], mid=mid,
                            k=r["k"]["rmse"], d=r["d"]["rmse"], sign=r["d"]["correct"], ksign=r["k"]["correct"])
            views[lib] = dict(rows=[trace(m) for m in METHODS],
                              nk=16-v["overall"][PRIMARY]["k"]["unresolved"],
                              n=8-v["overall"][PRIMARY]["d"]["unresolved"])
        data[level] = dict(change=row["change"], start=row["b0"], views=views)
    return PAGE.replace("@@DATA@@", encode(data).decode().strip()).replace(
        "@@HASH@@", digest(OUT/"receipts.sha256")).encode()


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Does a starting measurement help?</title>
<style>
:root{--ink:var(--foreground,CanvasText);--weak:color-mix(in srgb,var(--ink) 73%,transparent);
--line:var(--border,#c4c8cf);--old:var(--chart-3,#ae6d20);--new:var(--chart-1,#1e67bf);
--simple:var(--chart-2,#07866c)}
body{font:14px/1.45 var(--font-sans,system-ui);color:var(--ink);margin:0;font-variant-numeric:tabular-nums}
h1,h2,h3{font-size:17px;margin:0 0 5px;letter-spacing:-.01em}h2,h3{margin-top:14px}h3{font-size:15px}
p{margin:5px 0}label,.note,small,footer{font-size:12px;color:var(--weak)}
footer{overflow-wrap:anywhere;margin-top:12px}
.row,.legend{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;margin:10px 0}
label{flex:1;min-width:105px}select{font:inherit;font-size:14px;display:block;margin-top:3px;
color:var(--ink);background:var(--popover,Canvas);width:100%;padding:6px;border-radius:6px;border:1px solid var(--line)}
.legend{font-size:12px;margin:6px 0 2px}.legend span{white-space:nowrap}.legend b{font-size:15px}
svg{display:block;height:200px;width:100%}svg text{font:12px var(--font-sans,system-ui);fill:var(--weak)}
table{font:inherit;font-size:13px;border-collapse:collapse;width:100%}
td,th{padding:4px 1px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
td:first-child,th:first-child{text-align:left}
em{font-style:normal;font-weight:600}
details{margin-top:7px}summary{cursor:pointer;font-size:12px}
@media(max-width:480px){.row{gap:6px}select,table{font-size:12px}label{min-width:94px}
svg text,.legend,.note,small{font-size:11px}.legend{gap:3px 10px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We asked whether a starting measurement helps predict how a molecule bends under stress. It brought every main forecast closer but flipped a weak response the wrong way. A stronger squeeze made switching sides matter more for every molecule. The map predicted a weaker effect each time. Next, we should trace where it loses the strength of the squeeze.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-15 · PRELIMINARY / EXPLORATORY · 4 molecules · 16 new shapes</small>
<div class="row">
<label>Calculation<select id="level"><option value="large">Primary</option><option value="fixed_length">Energy check</option><option value="small">Smaller basis</option></select></label>
<label>References<select id="lib"><option value="opposed">Opposed</option><option value="together">Together</option></select></label>
<label>Molecule<select id="group"><option>FCN</option><option>FCO⁺</option><option>HCC⁻</option><option>NNH⁺</option></select></label>
</div>
<h3 id="profile">Bend resistance at fixed lengths <small>· Hartree/bohr²</small></h3>
<div class="legend"><span>◆ Calculated</span><span><b style="color:var(--old)">■</b> Original map</span>
<span><b style="color:var(--new)">●</b> Corrected map</span><span><b style="color:var(--simple)">▲</b> Tension rule</span></div>
<svg id="plot" role="img" aria-label="Fixed-length bend resistance in Hartree per squared bohr by bond displacement"></svg>
<p id="caption" class="note"></p><p id="change"></p>
<h3>Forecast error across all molecules</h3>
<p class="note">Lower errors are better. Signs count correct predictions of the total bend and the reversal direction.</p>
<table aria-label="Bending and reversal errors"><thead><tr><th>Forecast</th><th>Bend</th><th>Reversal</th><th>Signs</th></tr></thead>
<tbody id="scores"></tbody></table>
<details><summary>Other controls and mismatched corrections</summary>
<table aria-label="Additional controls"><thead><tr><th>Forecast</th><th>Bend</th><th>Reversal</th><th>Signs</th></tr></thead><tbody id="controls"></tbody></table></details>
<p class="note">Errors are root mean squares in Hartree/bohr². Reversal measures half the difference in fixed-length resistance when the squeeze changes sides. The starting shape is excluded from scoring.</p>
<footer>Receipt manifest SHA-256 · @@HASH@@</footer>
<script>
const data=@@DATA@@;
const by=id=>document.getElementById(id), fmt=x=>x.toFixed(5);
const names=['Original map','Corrected map','Hold resistance','Tension rule','Direct similarity','Fixed links','Matched strength','Shuffled links','Static overlap','Base features','Paired live','Paired direct','Rotate by 1','Rotate by 2','Rotate by 3'];
function draw(){
 const a=data[by('level').value],v=a.views[by('lib').value],g=by('group').selectedIndex,
       start=a.start[g],plot=by('plot'),width=plot.clientWidth,left=59,right=21;
 const series=[...v.rows.slice(0,2),v.rows[3],a].map(r=>{
   const h=i=>start+r.change[4*g+i];
   return [h(2),h(0),r.mid?r.mid[g]:start,h(1),h(3)];
 });
 const vals=series.flat(),lo=Math.min(...vals),hi=Math.max(...vals);
 const xx=d=>left+(d+.25)*2*(width-left-right), yy=y=>150-128*(y-lo)/(hi-lo);
 const ds=[-.25,-.15,0,.15,.25],colors=['var(--old)','var(--new)','var(--simple)','var(--ink)'];
 let svg='<title>Resistance at the starting shape and four displacements</title>';
 for(let i=0;i<=4;i++){
  const t=lo+i*(hi-lo)/4,y=yy(t);
  svg+='<line x1="'+left+'" x2="'+(width-right)+'" y1="'+y+'" y2="'+y+'" stroke="var(--line)"/>'+
       '<text x="'+(left-7)+'" text-anchor="end" y="'+(y+4)+'">'+t.toFixed(3)+'</text>';
 }
 ds.forEach(d=>{svg+='<text x="'+xx(d)+'" text-anchor="middle" y="172">'+(d>0?'+':'')+(d?d.toFixed(2):'Start')+'</text>'});
 svg+='<text x="'+(width/2)+'" text-anchor="middle" y="195">Change in first bond length (bohr)</text>';
 series.forEach((line,j)=>{
  const pts=line.map((y,i)=>xx(ds[i])+','+yy(y)).join(' ');
  const mark=['<rect x="-3" y="-3" width="6" height="6"/>','<circle r="4"/>','<path d="M0 -5L4 3H-4Z"/>','<path d="M0 -5L5 0L0 5L-5 0Z"/>'][j];
  svg+='<polyline points="'+pts+'" fill="none" stroke="'+colors[j]+'" stroke-width="2" stroke-dasharray="'+['6 4','none','2 3','none'][j]+'"/>';
  line.forEach((y,i)=>{if(i===2&&j!==3&&j!==0)return;
   svg+='<g fill="'+colors[j]+'" transform="translate('+xx(ds[i])+' '+yy(y)+')"><title>'+['Original','Corrected','Tension','Calculated'][j]+' '+fmt(y)+'</title>'+mark+'</g>'});
 });
 plot.innerHTML=svg;
 const delta=start-series[0][2];
 by('caption').textContent='The second bond changes by the opposite amount. The correction shifts the entire original curve by '+(delta>0?'+':'')+fmt(delta)+' Hartree/bohr². Lines connect calculated points.';
 const size=(line,i)=>Math.abs((line[2+i]-line[2-i])/2).toFixed(4);
 const describe=line=>size(line,1)+' → '+size(line,2);
 by('change').textContent='As the squeeze grows, the calculated reversal effect changes in size from '+describe(series[3])+'. The map before and after correction gives '+describe(series[1])+'.';
 const lines=v.rows.map((r,i)=>'<tr><td>'+(i===1?'<em>'+names[i]+'</em>':names[i])+'</td><td>'+fmt(r.k)+'</td><td>'+fmt(r.d)+'</td><td>'+r.ksign+'/'+v.nk+' · '+r.sign+'/'+v.n+'</td></tr>');
 by('scores').innerHTML=lines.slice(0,5).join('');
 by('controls').innerHTML=lines.slice(5).join('');
}
document.querySelectorAll('select').forEach(el=>el.addEventListener('change',draw));
window.addEventListener('resize',draw);draw();
</script></body></html>
"""


if __name__ == "__main__":
    page = render()
    path = OUT/"comparison.html"
    if path.exists():
        require(page == path.read_bytes(), "Comparison changed")
    else:
        with path.open("xb") as stream:
            stream.write(page)
