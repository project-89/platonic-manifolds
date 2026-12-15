"""Small offline figure generated from the verified reports."""
import argparse
import json

from .panel import HERE, digest


def bundle():
    report = json.loads((HERE/"scores/report.json").read_bytes())
    labels = {"qwen":"Adaptive 2D → Qwen 7B","atlas":"Adaptive 2D → ZeroNN",
              "fixed_qwen":"Frozen edges → Qwen 7B","fp_qwen":"ECFP4 → Qwen 7B",
              "descriptors_qwen":"Descriptors → Qwen 7B (12D)","live12_qwen":"Adaptive 2D → Qwen 7B (12D)",
              "counts":"Weighted token counts","distinct":"Disjoint arbitrary labels","ordinal":"Shared numeric ordering",
              **{f"gaussian{i}":f"Random dictionary {i+1}" for i in range(8)}}
    values = {}
    for name in labels:
        values[name] = {}
        for route,sets in report["arms"][name].items():
            values[name][route] = {k:dict(a=v["accuracy"]["real"],s=v["accuracy"]["shuffled"],
                d=v["margin"]["delta"],r=v.get("rank",{})) for k,v in sets.items()}
    return dict(labels=labels,values=values,n=dict(all=report["test_pairs"],negative=report["two_negative"]),
                examples=[row["text"] for row in json.loads((HERE/"panel/texts.json").read_bytes())["rows"]],
                report=digest(HERE/"scores/report.json"))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hydration · Wording transfer</title>
<style>
:root {--a:var(--chart-1,#007a80);--b:var(--chart-2,#97531e);--ink:var(--foreground,CanvasText);--sub:var(--muted-foreground,GrayText);--line:var(--border,#9995);font-family:var(--font-sans,system-ui)}
body{margin:0;color:var(--ink);font-size:14px;line-height:1.4;font-variant-numeric:tabular-nums}
h2{font-weight:610;letter-spacing:-.025em;line-height:1.22;font-size:20px;margin:5px 0 6px}
p{margin:4px 0}.soft,small,.caption{color:var(--sub);font-size:12px}
.caption{font-size:11px;letter-spacing:.085em;font-weight:600;text-transform:uppercase}
.options{display:flex;gap:12px;margin:14px 0 12px;align-items:center;flex-wrap:wrap}
select{color:var(--ink);background:var(--background,Canvas);border:1px solid var(--line);padding:6px 9px;font:inherit;border-radius:7px;max-width:100%}
label{display:flex;align-items:center;gap:5px;font-size:13px}input{accent-color:var(--a);height:16px;width:16px}
.scale{margin:12px 0;border-block:1px solid var(--line);padding:8px 0;font-size:13px}
.line{display:grid;grid-template-columns:20px auto;align-items:baseline;gap:3px;margin:3px 0}
.row{display:grid;grid-template-columns:56px 1fr 61px 67px 65px;gap:9px;align-items:center;font-size:13px;min-height:34px}
.row>:nth-child(n+3){text-align:right}.head{color:var(--sub);font-size:11px;min-height:25px}
.bar{position:relative;height:14px;border-radius:3px;background:color-mix(in srgb,var(--ink) 6%,transparent)}
.bar:after{content:"";position:absolute;top:-3px;bottom:-3px;left:50%;border-left:1px dashed var(--ink);opacity:.73}
.fill{height:100%;background:var(--a);border-radius:3px}.same .fill{background:var(--b);opacity:.63}
#ranks{font-size:13px;margin:13px 0 6px}#ranks b{font-weight:610}
.note{border-top:1px solid var(--line);margin-top:12px;padding-top:9px;font-size:12px;color:var(--sub)}
@media(max-width:500px){.row{grid-template-columns:42px 1fr 47px 44px 50px;gap:5px;font-size:12px}.row.head{font-size:10px}.options{gap:6px}select{width:100%}.soft{font-size:12px}h2{font-size:18px}}
</style>
<div class="caption">I5G · Preliminary / exploratory</div>
<h2>Does the match survive a change of words?</h2>
<p id="context"></p>
<div class="options">
<select id="arm" aria-label="Representation and control"></select>
<label><input type="checkbox" id="neg">Both transfers favorable</label>
</div>
<div class="scale">
<div class="soft">Two ways to describe the same energy range, −4 to below −2 kcal/mol</div>
<div class="line"><b>A</b><span id="a"></span></div><div class="line"><b>B</b><span id="b"></span></div>
</div>
<div class="row head"><span>Fit → test</span><span>Assignment accuracy</span><span>Real</span><span>Shuffled</span><span>Δ margin</span></div>
<div id="rows" aria-live="polite"></div>
<p class="soft">Dashed line at 50% chance. Shuffling swaps the descriptions within each reference pair.</p>
<p id="ranks"></p>
<p class="note">One decision assigns two candidate descriptions to two molecules matched on size. Δ margin measures the change in mean signed score over shuffled fits. Tiny margins can still produce decisive-looking accuracies.</p>
<script>
const data=DATA_HERE, by=id=>document.getElementById(id), pct=x=>(100*x).toFixed(1)+'%';
const fmt=x=>x===0?'0':Math.abs(x)<.0001?x.toExponential(1):(x>0?'+':'')+x.toFixed(4);
for(const [key,label] of Object.entries(data.labels))by('arm').add(new Option(label,key));
by('a').textContent=data.examples[2];by('b').textContent=data.examples[7];
function draw(){
 const group=by('neg').checked?'negative':'all',n=data.n[group],values=data.values[by('arm').value];
 by('context').textContent='Fit on 48 reference pairs. Test on '+n+' held-out pairs with the same or different wording.';
 by('rows').innerHTML=['AB','BA','AA','BB'].map(key=>{
 const {a,s,d}=values[key][group];
 return '<div class="row '+(key[0]===key[1]?'same':'')+'"><b>'+key[0]+' → '+key[1]+'</b><div class="bar"><div class="fill" style="width:'+pct(a)+'"></div></div><b>'+pct(a)+'</b><span>'+pct(s)+'</span><span>'+fmt(d)+'</span></div>';
 }).join('');
 const ab=values.AB[group].r,ba=values.BA[group].r;
 by('ranks').innerHTML='Of '+ab.assignments+' ways to assign the test phrases, <b>'+ab.at_least_as_good+' (A → B)</b> and <b>'+ba.at_least_as_good+' (B → A)</b> scored at least as well as the intended order, including that order.';
}
by('arm').onchange=draw;by('neg').onchange=draw;draw();
</script></html>
"""


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    html = PAGE.replace("DATA_HERE",json.dumps(bundle(),allow_nan=False,separators=(",",":")))
    path = HERE/"comparison.html"
    if args.write:
        with path.open("x") as out:
            out.write(html)
    if path.read_text()!=html:
        raise ValueError("Chart mismatch")
    print("Verified chart",digest(path))
