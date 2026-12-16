"""Build the offline M3D-08 force trace from the primary archived placements."""

import gzip
import hashlib
import html
import json
from pathlib import Path
from statistics import fmean


STORY = """We asked when misleading neighbors begin to affect the substitutions. Most of the extra force error appeared during placement, before the links changed. Pushing harder away from crowded regions gave more influence to examples with large force changes. A shuffle did surprisingly well, so the next test should repeat that comparison on fresh examples."""
DIRECTORY = Path("results/molecular_3d_reconstructed/insertion01")
DONORS = {"R1": "Hydrogen exchange", "R2": "Proton transfer",
          "R4": "Cycloaddition", "R5": "Amide"}


def display_data(raw):
    """Choose the example at full precision, then store only display quantities."""
    refs, queries = raw["references"], raw["queries"]
    columns = [[j for j, ref in enumerate(refs) if ref[0] == rid] for rid in DONORS]
    targets = {tuple(q): y[0] for q, y in zip(queries, raw["targets"], strict=True)}
    scales = {
        rid: fmean(((y - targets[rid, image, -1]) / 2) ** 2
                   for (path, image, d), y in targets.items() if path == rid and d == 1)
        for rid in ("R3", "R6")
    }
    half, one = (raw["arms"][arm]["stages"] for arm in ("half", "one"))

    def increase(i):
        y = targets[tuple(queries[i])]
        a, b = one[-1]["pred"][i][0], half[-1]["pred"][i][0]
        return ((a - y) ** 2 - (b - y) ** 2) / scales[queries[i][0]]

    example = max(range(len(queries)), key=increase)

    def placement(stage, i):
        w = stage["weights"][i]
        top = max(range(len(w)), key=w.__getitem__)
        shares = [round(100 * sum(w[j] for j in group), 2) for group in columns]
        return [float(f'{stage["pred"][i][0]:.9g}'), shares, top, round(100 * w[top], 2)]

    rows = [dict(key=q, target=targets[tuple(q)],
                 half=[placement(stage, i) for stage in half],
                 one=[placement(stage, i) for stage in one])
            for i, q in enumerate(queries)]
    return dict(example=example, rows=rows, refs=refs, donors=DONORS)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When force forecasts diverge</title>
<style>
:root{--half:var(--chart-1,#1862ae);--one:var(--chart-3,#ac4e15);
  --rule:var(--border,#d9dce2);--ink:var(--foreground,CanvasText);
  --quiet:color-mix(in srgb,var(--foreground,CanvasText) 82%,transparent)}
body{margin:0;color:var(--ink);font:14px/1.45 var(--font-sans,system-ui,sans-serif);
  font-variant-numeric:tabular-nums}
main{max-width:820px;margin:auto}
h1,h2,h3,p{margin:0 0 6px}
h1,h2{font-size:18px;letter-spacing:-.02em}
h2{margin-top:18px}
h3{font-size:15px;margin-top:16px}
small,.note,label,footer{color:var(--quiet);font-size:12px}
.controls{display:grid;grid-template-columns:1fr 1fr 1.7fr;gap:10px;margin:14px 0 7px}
select{display:block;width:100%;margin-top:3px;padding:6px;border:1px solid var(--rule);
  border-radius:var(--radius,8px);font:14px var(--font-sans,system-ui,sans-serif);
  color:var(--ink);background:var(--popover,Canvas)}
button{color:inherit;font:inherit;background:none;padding:0;border:0;
  text-decoration:underline;text-underline-offset:3px;cursor:pointer}
:focus-visible{outline:2px solid var(--ring,currentColor);outline-offset:2px}
.half{--line:var(--half)}.one{--line:var(--one)}
.values{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:10px}
.values div{border-top:3px solid var(--line);padding-top:4px}
.values .actual{border-top:2px dashed var(--ink)}
strong{display:block;font-size:clamp(14px,2.6vw,19px);font-weight:600}
svg{display:block;width:100%;height:196px;cursor:pointer}
svg text{font-size:12px;fill:var(--quiet)}
svg .mark{fill:var(--ink);font-weight:bold}
.slider{display:flex;align-items:center;gap:12px;color:inherit;font-size:14px}
#overview{height:172px;cursor:default}
input{min-width:0;flex:1;accent-color:var(--primary,var(--half));height:24px}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:13px}
th,td{padding:6px 0 6px 12px;text-align:right;border-bottom:1px solid var(--rule)}
th:first-child{text-align:left;padding-left:0;width:36%;font-weight:500}
thead th{font-weight:600}
thead th span{border-bottom:3px solid var(--line);padding-bottom:4px}
.share{text-align:right;display:block;margin-top:3px;height:5px;border-radius:3px;
  background:linear-gradient(to right,var(--line) var(--pct),var(--rule) var(--pct))}
footer{margin-top:12px;overflow-wrap:anywhere}
@media(max-width:420px){th,td{padding-left:6px}table{font-size:12px}.controls{gap:6px}}
</style>
</head>
<body>
<main>
<h1>Story Emerging from the Data</h1>
<p>@@INTRO@@</p>
<h2>Technical Details &amp; Receipts</h2>
<p class="note">M3D-08 · PRELIMINARY / EXPLORATORY · Primary 16D map, p = 1</p>
<p>The two rules place the same arrival among 164 fixed references. The stronger
rule pushes harder away from crowded directions. Stage 0 is the fixed-link control.
Each later stage adds one update to the arrival’s links, then repeats placement
with a budget of 40 steps.</p>
<h3>Average force error across the substitutions</h3>
<p class="note">Lower is better · <b style="color:var(--half)">● Gentler</b> ·
<b style="color:var(--one)">■ Stronger</b> · Dashed line, predict no change</p>
<svg id="overview" role="img" aria-label="The force error gap emerged on the initial links and persisted as they changed."></svg>
<p class="note">The gap before the first link update was @@BEFORE@@, or @@SHARE@@ of the final gap of @@FINAL@@.
Each path’s squared error is normalized separately before averaging.</p>
<h3>Follow an individual approach</h3>
<div class="controls">
  <label>Path<select id="path"></select></label>
  <label>Image<select id="image"></select></label>
  <label>Direction<select id="dir">
    <option value="1">+1 increasing</option><option value="-1">−1 decreasing</option>
  </select></label>
</div>
<p class="note"><button id="reset">Opening example</button> · Largest increase in
normalized squared error at stage 8 across all 76 approaches, stronger minus gentler.
This is an extreme case.</p>
<h3>Change in force magnitude per unit of path distance</h3>
<p class="note">Hartree / (bohr² √u) · The dashed line shows the archived next step.</p>
<div class="values" aria-live="polite">
  <div class="half">Gentler · q = ½<strong id="half"></strong></div>
  <div class="one">Stronger · q = 1<strong id="one"></strong></div>
  <div class="actual">Actual<strong id="target"></strong></div>
</div>
<svg id="plot" role="img" aria-label="Force forecasts by link update stage"></svg>
<label class="slider">Stage <b id="stage"></b><input type="range" min="0" max="8" value="8" id="step"></label>
<h3>Where the votes come from</h3>
<table>
  <thead><tr><th scope="col">Reference path</th>
    <th class="half" scope="col"><span>q = ½</span></th>
    <th class="one" scope="col"><span>q = 1</span></th></tr></thead>
  <tbody id="votes"></tbody>
</table>
<footer>
<p>Each bar shows a path’s share of the vote at the selected stage. The strongest
individual vote lists path, image and direction. Both rules use an effective vote
size of 10. Percentages are rounded.</p>
<p>R3 and R6 were held out together. For the opening comparison, each squared
error is divided by its path’s mean squared half-difference between the two
directional targets at each image.</p>
<p>Source · <code>d16_one.json.gz</code><br>SHA-256 · <code>@@DIGEST@@</code></p>
</footer>
</main>
<script>
const {rows, refs, donors, example} = @@DATA@@;
const el = id => document.getElementById(id);
const overview = el('overview'), series = @@SERIES@@;
function drawOverview(){
  const width=overview.clientWidth, divider=Math.round(width*.58);
  let markup='';
  const y=v=>132-11*v;
  for(const v of [0,5,10]){
    markup+='<text text-anchor="end" x="19" y="'+(y(v)+4)+'">'+v+'</text>';
    markup+='<path d="M25 '+y(v)+' H'+(width-10)+'" stroke="var(--rule)"/>';
  }
  for(const [panel,start,end,caption] of [[0,25,divider-12,'Initial budget'],[1,divider+12,width-10,'Link updates']]){
    const max=panel===0?40:8, x=i=>start+i*(end-start)/max;
    markup+='<path d="M'+start+' '+y(series.zero)+' H'+end+'" stroke="var(--ink)" stroke-dasharray="4 4"/>';
    markup+='<text text-anchor="middle" x="'+((start+end)/2)+'" y="166">'+caption+'</text>';
    for(const tick of [0,max/2,max]){
      markup+='<text text-anchor="middle" x="'+x(tick)+'" y="148">'+tick+'</text>';
    }
    for(const key of ['half','one']){
      const vals=series[key][panel], pts=vals.map((v,i)=>x(i)+','+y(v)).join(' ');
      markup+='<polyline stroke-width="2.2" stroke="var(--'+key+')" fill="none" points="'+pts+'"/>';
      vals.forEach((v,i)=>{
        if(panel===0 && i%5) return;
        markup+=key==='half' ? '<circle cx="'+x(i)+'" cy="'+y(v)+'" r="2.6" fill="var(--half)"/>' :
          '<rect x="'+(x(i)-2.6)+'" y="'+(y(v)-2.6)+'" width="5.2" height="5.2" fill="var(--one)"/>';
      });
    }
  }
  overview.innerHTML=markup;
}
drawOverview();
new ResizeObserver(drawOverview).observe(overview);
const plot = el('plot'), step = el('step'), fields = ['path','image','dir'].map(el);
for (const k of [0,1]) {
  for (const value of new Set(rows.map(row => row.key[k])))
    fields[k].add(new Option(value,value));
}
const fmt = (v,n=5) => v === 0 ? '0' : v.toPrecision(n).replace('-', '−');
const pct = x => x.toFixed(2)+'%';
function draw(row, t) {
  const a = row.half.map(v => v[0]), b = row.one.map(v => v[0]);
  const low = Math.min(...a,...b,row.target), high = Math.max(...a,...b,row.target);
  const pad = (high-low || Math.abs(high) || 1)*0.08;
  const bottom = low-pad, span = high-low+2*pad;
  const x = i => 66 + i*(plot.clientWidth-78)/8;
  const y = v => 166-150*(v-bottom)/span;
  let svg = '';
  for (let j=0; j<=4; j++) {
    const v = bottom+j*span/4;
    svg += `<path d="M66 ${y(v)} H${x(8)}" stroke="var(--rule)"/>
      <text x="59" y="${y(v)+4}" text-anchor="end">${fmt(v,3)}</text>`;
  }
  svg += `<path d="M${x(t)} 8 V172" stroke="var(--ink)" opacity=".3"/>
    <path d="M66 ${y(row.target)} H${x(8)}" stroke="var(--ink)" stroke-width="1.8"
      stroke-dasharray="5 4"/>`;
  for (const [name,values] of [['half',a],['one',b]]) {
    const points = values.map((v,i) => x(i)+','+y(v)).join(' ');
    svg += `<polyline points="${points}" stroke="var(--${name})" stroke-width="2.3" fill="none"/>`;
    values.forEach((v,i) => {
      const r = i===t ? 5 : 2.6;
      svg += name==='half'
        ? `<circle cx="${x(i)}" cy="${y(v)}" r="${r}" fill="var(--half)"/>`
        : `<rect x="${x(i)-r}" y="${y(v)-r}" width="${2*r}" height="${2*r}" fill="var(--one)"/>`;
    });
  }
  plot.innerHTML = svg+a.map((_,i) => `<text x="${x(i)}" y="189" text-anchor="middle"
    class="${i===t?'mark':''}">${i}</text>`).join('');
}
function update() {
  const row = rows.find(r => fields.every((field,i) => field.value===String(r.key[i])));
  const t = Number(step.value), pair = [row.half[t],row.one[t]];
  el('stage').textContent = t;
  el('target').textContent = fmt(row.target);
  el('half').textContent = fmt(pair[0][0]);
  el('one').textContent = fmt(pair[1][0]);
  draw(row,t);
  const line = (title,cell) => `<tr><th scope="row">${title}</th>`+
    pair.map((v,i) => `<td class="${i?'one':'half'}">${cell(v)}</td>`).join('')+'</tr>';
  el('votes').innerHTML = Object.entries(donors).map(([id,name],k) =>
    line(id+' · '+name, v => `${pct(v[1][k])}<span class="share" style="--pct:${pct(v[1][k])}"></span>`)
  ).join('') + line('Strongest vote', v => {
    const [id,index,d] = refs[v[2]];
    return `${id} · ${index} · ${d===1?'+1':'−1'}<br>${pct(v[3])}`;
  });
}
function reset() {
  fields.forEach((field,i) => field.value=rows[example].key[i]);
  step.value = 8;
  update();
}
plot.onclick = e => {
  step.value = Math.round(8*(e.clientX-plot.getBoundingClientRect().left-66)/(plot.clientWidth-78));
  update();
};
fields.forEach(field => field.onchange=update);
step.oninput = update;
el('reset').onclick = reset;
reset();
new ResizeObserver(update).observe(plot);
</script>
</body>
</html>
"""


def render(receipt, summary):
    primary = json.loads(summary)["maps"]["d16_one"]
    stages = primary["stages"]
    series = {"zero": primary["zero"]["force"]["loss"]["family"]}
    for key in ("half", "one"):
        initial = stages[0][key]["inner"]["force"].values()
        series[key] = [[fmean(v) for v in zip(*initial, strict=True)],
                       [s[key]["endpoint"]["force"]["loss"]["family"] for s in stages]]
    before, final = (s["gap"]["force"]["loss"]["family"] for s in (stages[0], stages[-1]))
    data = display_data(json.loads(gzip.decompress(receipt)))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return (PAGE.replace("@@DATA@@", payload)
            .replace("@@DIGEST@@", hashlib.sha256(receipt).hexdigest())
            .replace("@@SERIES@@", json.dumps(series, allow_nan=False))
            .replace("@@BEFORE@@", f"{before:.2f}").replace("@@FINAL@@", f"{final:.2f}")
            .replace("@@SHARE@@", f"{before/final:.1%}")
            .replace("@@INTRO@@", html.escape(STORY)))


if __name__ == "__main__":
    page = render((DIRECTORY / "d16_one.json.gz").read_bytes(), (DIRECTORY / "summary.json").read_bytes())
    output = DIRECTORY / "trace.html"
    if output.exists():
        if output.read_bytes() != page.encode():
            raise ValueError("Rendered trace differs from archive")
        print("Verified", output)
    else:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(page)
