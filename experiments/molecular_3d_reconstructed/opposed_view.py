"""Read-only, offline view of the M3D-14 sealed comparison."""

import json

from .adapter import digest, require
from .native_run import check, encode
from .opposed_atlas import TEST
from .opposed_run import OUT, read

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which squeeze changes the bend?</title>
<style>
:root{--ink:var(--foreground,CanvasText);--mutedInk:color-mix(in srgb,var(--ink) 73%,transparent);
--line:var(--border,#c8cbd1);--both:var(--chart-1,#2662c6);--opp:var(--chart-2,#068263)}
body{margin:0;color:var(--ink);font:14px/1.46 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
h1,h2,h3{font-size:17px;letter-spacing:-.015em;margin:0 0 6px}h2,h3{margin-top:16px}
h3{font-size:15px}p{margin:6px 0}small,footer,label,.note{font-size:12px;color:var(--mutedInk)}
.row,.legend{display:flex;gap:8px 14px;margin:10px 0;flex-wrap:wrap}
.legend{font-size:12px;align-items:center}.legend b{font-size:16px}
label{flex:1;min-width:116px}select{display:block;width:100%;margin:4px 0 0;padding:6px;
border:1px solid var(--line);border-radius:6px;font:inherit;font-size:14px;
background:var(--popover,Canvas);color:var(--ink)}
svg{display:block;width:100%}svg text{font:12px var(--font-sans,system-ui);fill:var(--ink)}
#effects{height:342px}#geometry{height:105px}
table{width:100%;font:inherit;font-size:13px;border-collapse:collapse}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:5px 1px}
td:first-child,th:first-child{text-align:left}footer{overflow-wrap:anywhere;margin-top:12px}
@media(max-width:450px){.legend,.row{gap:7px}.legend,table,small{font-size:11px}
svg text{font-size:11px}select{font-size:13px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We tested whether showing the map opposite bond movements helped it predict how bending changes when a squeeze switches sides. It didn’t. The map with opposite movements consistently predicted too much resistance in the main calculation. Most of its error came from misjudging how stiff each molecule was on average. Next we should check whether a single measurement at the starting shape can correct that offset across other shapes.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-14 · PRELIMINARY / EXPLORATORY · 25 references per map · 8 test pairs</small>
<h3>How does moving the squeeze change resistance?</h3>
<p>Each test reverses the squeeze while keeping the ends the same distance apart. In the references, Together changes both bonds in the same direction. Opposed shortens one while lengthening the other.</p>
<div class="row">
<label>Compare<select id="quantity"><option value="d">Reversal effect</option><option value="m">Mean resistance</option></select></label><label>Calculation<select id="level"><option value="large">Primary</option><option value="fixed_length">Fixed lengths</option><option value="small">Smaller basis</option></select></label>
<label>Prediction rule<select id="method">
<option value="response/live/split">Adaptive links</option>
<option value="response/direct/split">Direct similarity</option>
<option value="response/fixed/split">Fixed links</option>
<option value="response/matched/split">Matched strength</option>
<option value="response/shuffled/split">Shuffled links</option>
<option value="paired/live/split">Keep pair data together</option>
<option value="base/live/split">Base features</option>
<option value="static/live/split">Static overlap</option>
<option value="mean/split">Mean resistance</option><option value="zero">Zero total response</option>
</select></label></div>
<div class="legend"><span>◆ Calculated</span><span><b style="color:var(--both)">●</b> Together</span>
<span><b style="color:var(--opp)">■</b> Opposed</span></div>
<svg id="effects" role="img" aria-label="Signed change in bending resistance on reversing which bond is shorter"></svg>
<p class="note" id="explain"></p>
<table aria-label="Errors for both sets"><thead><tr><th>Map</th><th>Bend error</th><th>Reversal error</th><th>Side correct</th></tr></thead>
<tbody id="overall"></tbody></table>
<p class="note" id="control"></p>
<h3>Compare the two shapes</h3>
<div class="row"><label>Molecule<select id="group"><option>FCN</option><option>FCO⁺</option><option>HCC⁻</option><option>NNH⁺</option></select></label>
<label>Shift per bond<select id="mag"><option>0.10 bohr</option><option selected>0.20 bohr</option></select></label></div>
<svg id="geometry" role="img" aria-label="Positions of the same three atoms in the two imposed structures"></svg>
<table aria-label="Resistance for selected pair"><thead><tr><th>Resistance</th><th>First squeezed</th><th>Second squeezed</th><th>Half change</th></tr></thead>
<tbody id="pair"></tbody></table>
<p class="note">Bond lengths above are in bohr. Each value subtracts the tension measured along the straight molecule. Errors are root mean square errors.</p>
<footer id="footer"></footer>
<script>
const data=@@DATA@@, get=id=>document.getElementById(id), names=['FCN','FCO⁺','HCC⁻','NNH⁺'],
ids=['FCN','FCO','HCC','NNH'], kinds=['together','opposed'], labels=['Together','Opposed'],
cs=['var(--both)','var(--opp)'], fmt=v=>v.toFixed(5).replace('-','−');
function row(id,labels){const tr=get(id).insertRow();labels.forEach(x=>tr.insertCell().textContent=x)}
function shape(svg,tag,attr,words){
 const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
 Object.entries(attr).forEach(([k,v])=>e.setAttribute(k,v));if(words!==undefined)e.textContent=words;svg.append(e)
}
function line(s,x1,y1,x2,y2,stroke,w=1){shape(s,'line',{x1,y1,x2,y2,stroke,'stroke-width':w})}
function txt(s,x,y,label,side='middle'){shape(s,'text',{x,y,'text-anchor':side},label)}
function graph(d,series,index,isMean){
 const s=get('effects'),w=s.clientWidth, left=w<440?72:88,right=w-12;
 s.replaceChildren();
 const vals=[...d,...series.flat()],extent=Math.max(.001,...vals.map(Math.abs))*1.08,
 lo=isMean?Math.min(0,...vals)*1.08:-extent, x=v=>left+(right-left)*(v-lo)/(extent-lo);
 txt(s,left,13,isMean?'Less resistant':'First squeezed','start');
 txt(s,right,13,isMean?'More resistant':'Second squeezed','end');
 for(const v of [0,.25,.5,.75,1]){
  const z=lo+(extent-lo)*v,xx=x(z);line(s,xx,24,xx,315,z?'var(--line)':'var(--mutedInk)');
  if(w>430||v===0||v===.5||v===1)txt(s,xx,334,z?z.toFixed(3).replace('-','−'):'0',v===0?'start':v===1?'end':'middle')
 }
 if(isMean&&lo<0)line(s,x(0),24,x(0),315,'var(--mutedInk)');
 d.forEach((value,i)=>{
  const h=42+36*i;
  if(i===index)shape(s,'rect',{x:0,y:h-17,width:w,height:34,fill:'var(--both)',opacity:.09,rx:4});
  if(i%2===0)line(s,0,h-18,w,h-18,'var(--line)');
  txt(s,0,h+4,names[Math.floor(i/2)]+'  '+(i%2?'0.20':'0.10'),'start');
  const xx=x(value);
  line(s,xx,h-10,xx,h+10,'var(--mutedInk)');
  shape(s,'path',{d:'M '+xx+' '+(h-5)+' l5 5 -5 5 -5 -5 Z',fill:'var(--ink)'});
  series.forEach((r,j)=>{
   const xxp=x(r[i]),yy=h+(j?9:-9);
   line(s,xx,yy,xxp,yy,cs[j],1.5);
   if(j)shape(s,'rect',{x:xxp-4,y:yy-4,width:8,height:8,fill:cs[j]});
   else shape(s,'circle',{cx:xxp,cy:yy,r:4,fill:cs[j]})
  })
 })
}
function molecule(index,step){
 const s=get('geometry'), w=s.clientWidth, a=data.design[ids[index]],x0=w<460?91:100,x2=w-18;
 s.replaceChildren();
 for(let i=0;i<2;i++){
  const h=30+51*i,d=i?step:-step,L=a[2]+d,R=a[3]-d,x1=x0+(x2-x0)*L/(L+R);
  txt(s,0,h+4,(i?'Second':'First')+' short','start');
  line(s,x0,h,x1,h,i?'var(--line)':'var(--ink)',3);
  line(s,x1,h,x2,h,i?'var(--ink)':'var(--line)',3);
  txt(s,(x0+x1)/2,h-7,L.toFixed(2));txt(s,(x1+x2)/2,h-7,R.toFixed(2));
  [x0,x1,x2].forEach((cx,j)=>{
   shape(s,'circle',{cx,cy:h,r:12,stroke:'var(--mutedInk)',fill:'var(--background,Canvas)'});
   txt(s,cx,h+4,{1:'H',6:'C',7:'N',8:'O',9:'F'}[a[0][j]])
  })
 }
}
function update(){
 const mode=get('level').value,r=data[mode],method=get('method').value,g=get('group').selectedIndex,
 m=get('mag').selectedIndex,i=g*2+m, libs=kinds.map(k=>r.libs[k][method]);
 const q=get('quantity').value, isMean=q==='m';
 graph(r[q],libs.map(a=>a[q]),i,isMean);
 get('effects').setAttribute('aria-label',isMean?'Mean resistance of each pair':'Half change in resistance on reversal');
 get('explain').textContent=(isMean?'Average resistance to bending at fixed bond lengths across both shapes.':'Half the change in resistance at fixed lengths. Points to the right mean greater resistance when the second bond is squeezed.')+' Units are Hartree/bohr². Each row gives the shift per bond in bohr.';
 molecule(g,m ? .2 : .1);
 get('overall').replaceChildren();get('pair').replaceChildren();
 function add(label,v){row('pair',[label,fmt(v[2*i]),fmt(v[2*i+1]),fmt((v[2*i+1]-v[2*i])/2)])}
 add('Calculated',r.b);
 libs.forEach((a,j)=>{
  row('overall',[labels[j],fmt(a.kErr),fmt(a.dErr),a.correct+' / '+r.resolved]);
  add(labels[j],a.b)
 });
 get('control').textContent='Predicting no change on reversal gives error '+fmt(r.nullError)+'. The last column counts correct choices of the more resistant side. Even a zero total forecast gets every side right here, because subtracting the known tension gives the correct signs.';
 get('footer').textContent='Primary method with '+(mode==='large'?'the larger basis':mode==='small'?'the smaller basis':'fixed-length energy checks')+
  ' · Coverage '+r.coverage+' · Settling '+r.settling+'. '+(mode==='large'?'':'Sensitivity only. ')+
  'Restricted Hartree–Fock on prescribed structures. Manifest SHA-256 @@HASH@@'
}
document.querySelectorAll('select').forEach(s=>s.onchange=update);window.addEventListener('resize',update);update();
</script></body></html>
"""


def render():
    check(OUT)
    s = json.loads((OUT/"summary.json").read_bytes())
    preds = read("forecasts")["predictions"]
    data = dict(design=TEST)
    for level in ("large", "small", "fixed_length"):
        a = s[level]
        def resistance(k):
            return [x-t for x, t in zip(k, a["t"], strict=True)]

        libs = {}
        for lib, scores in a["libraries"].items():
            p = preds["small" if level == "small" else "large"][lib]["pred"]
            libs[lib] = {
                k: dict(b=resistance(p[k]), m=scores["pairs"][k]["m"], d=scores["pairs"][k]["d"], kErr=row["k"]["rmse"],
                        dErr=row["d"]["rmse"], correct=row["d"]["correct"])
                for k, row in scores["overall"].items() if k.endswith("/split") or k == "zero"}
        data[level] = dict(b=resistance(a["truth"]), m=a["m"], d=a["d"], coverage=a["coverage"],
                           settling=a["settling"], libs=libs, nullError=a["zero_d"]["rmse"],
                           resolved=8-a["zero_d"]["unresolved"])
    return PAGE.replace("@@DATA@@", encode(data).decode().strip()).replace(
        "@@HASH@@", digest(OUT/"receipts.sha256")).encode()


if __name__ == "__main__":
    page = render()
    path = OUT/"comparison.html"
    if path.exists():
        require(page == path.read_bytes(), "Comparison changed")
    else:
        with path.open("xb") as stream:
            stream.write(page)
