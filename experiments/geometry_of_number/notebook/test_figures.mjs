// Exercise the inline arithmetic and event handlers without opening a browser.
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

function figure(name) {
    const html = readFileSync(new URL(name + '.html', import.meta.url), 'utf8');
    const elements = {};
    const element = () => ({
        children: [],
        append(child) { this.children.push(child); },
        setAttribute(key, value) { this[key] = value; }
    });
    const document = {createElement: element, getElementById(id) {
        assert(html.includes('id="' + id + '"'), id);
        const item = elements[id] ??= element();
        if (item.value === undefined) {
            const select = html.split('<select id="' + id + '"')[1];
            if (select && select.split('</select>')[0].includes('<option')) {
                const [,value,label] = select.match(/<option(?: value="([^"]+)")?>([^<]*)/);
                item.value = value || label;
            }
        }
        return item;
    }};
    const buttons=Array.from(html.matchAll(/<button[ >]/g),element);
    document.querySelectorAll = tag => {
        assert.equal(tag, 'button');
        return buttons;
    };
    document.querySelector = key => document.getElementById(key.slice(1));
    const context = vm.createContext({document, requestAnimationFrame() {}, cancelAnimationFrame() {}});
    const run = source => vm.runInContext(source, context);
    run(html.split('<script>')[1].split('</script>')[0]);
    return {elements, run, buttons};
}

const {elements, run} = figure('choice');
const values = [1, 2, 4];
for (const i of values.keys()) for (const j of values.keys()) {
    elements.a.value = String(i);
    elements.b.value = String(j);
    elements.a.onchange();
    elements.check.onclick();
    const result = values[i] * values[j] % 7;
    assert.equal(elements.label.textContent, result);
    for (const id of ['lrows', 'rrows']) assert.match(elements[id].innerHTML, /Perfect agreement/);
    elements.choose.onclick();
    assert(elements.rrows.innerHTML.includes('Unique answer · ' + result));
    assert.match(elements.lrows.innerHTML, /All answers tie/);
    for (const k of values.keys()) {
        assert.equal(run(`score(${i},${j},${k},true)`), values[k] === result ? 1 : -0.5);
        assert.equal(run(`score(${i},${j},${k},false)`), 1);
    }
}

const plane = figure('plane').elements;
for (const sign of [1, -1]) {
    for (let t = 1; t <= 4; t++) {
        assert.equal(plane.v.transform, 'rotate(' + (-90 * ((t*sign+4) % 4)) + ')');
        plane.again.onclick();
    }
    plane.reverse.onclick();
}
plane.reset.onclick();
assert.equal(plane.v.transform, 'rotate(-90)');

const clock = figure('settling');
const worst = () => clock.run('Math.max(...edges.map((_,i)=>error(i)))');
assert(worst() < 1e-10);
clock.elements.bump.onclick();
assert(Math.abs(worst() - 85) < 1e-10);
clock.run('for(let j=0;j<2500;j++)animate()');
assert(worst() < 1e-8);
assert(clock.run('k.every(w=>w>1) && Math.abs(x[4]-102*rad)>.01'));
clock.elements.swap.onclick();
assert(worst() < 1e-8);
clock.elements.zero.onclick();
clock.run('animate()');
assert(clock.run('ids.every(i=>x[i]===0)'));
clock.elements.reset.onclick();
assert(worst() < 1e-10);
console.log('PASS candidate scores, plane orientation and settling controls');

const impulse = figure('response');
for (const id of ['a', 'b', 'c', 'pair', 'bond']) {
    const ui = impulse.elements;
    ui[id].onclick();
    assert.equal(ui[id]['aria-pressed'], 'true');
    const start = Array.from(impulse.run('inputs[selected]'));
    const initial = start[0]+start[1]-start[2];
    for (let percent=0; percent<=100; percent++) {
        ui.relax.value = String(percent);
        ui.relax.oninput();
        const [a,b,c] = impulse.run('response(inputs[selected],Number($("relax").value)/100)');
        assert(Math.abs(a+b-c - initial*(1-percent/100)) < 1e-14);
        // Independent invariants spanning the two-dimensional kernel.
        assert(Math.abs(a+c-start[0]-start[2]) < 1e-14);
        assert(Math.abs(b+c-start[1]-start[2]) < 1e-14);
        assert(!ui.hands.innerHTML.includes('NaN'));
    }
    assert.equal(ui.error.textContent, '0');
    if (id === 'a') assert.match(ui.hands.innerHTML, /\+2\/3.*−1\/3.*\+1\/3/);
}
console.log('PASS site impulses, supplied turn and pure bond change');

const archive = '../../../results/geometry_of_number/living/';
const panel = figure(archive + 'comparison').elements;
const {groups} = JSON.parse(readFileSync(new URL(archive + 'run/report.json', import.meta.url), 'utf8'));
assert.equal(panel.box.children.length, Object.keys(groups).length);
for (const [key, group] of Object.entries(groups)) {
    panel.box.value = key;
    panel.box.onchange();
    assert.equal(panel.times.children.length, group.times.length);
    for (const [i, t] of group.times.entries()) {
        const selected = panel.times.children[i];
        selected.onclick();
        assert.equal(selected['aria-pressed'], 'true');
        assert.equal(selected.textContent, t.t);
        const rows = [t.live, t.fixed, t.matched, t.strong, t.direct, t.shuffled, t.cosine, group.roles, group.forced];
        const labels = [...panel.plot.innerHTML.matchAll(/<b>([\d.]+)%<\/b>/g)].map(match => match[1]);
        assert.deepEqual(labels, rows.map(row => (row.accuracy * 100).toFixed(1)));
        assert(panel.count.textContent.includes(t.live.correct + ' of ' + t.live.n + ' correct'));
    }
}
console.log('PASS all hidden-product comparisons and delays against the trial report');

const folder = '../../../results/geometry_of_number/trace/';
const trace = figure(folder + 'comparison').elements;
const fetchReport = key => JSON.parse(readFileSync(new URL(folder+'run/'+key+'.json',import.meta.url),'utf8'));
const trials = fetchReport('weak').pooled.horizons;
const replay = fetchReport('memory').cases;
function fractions(item) {
    return [...item.innerHTML.matchAll(/<b>(\d+) \/ (\d+)<\/b>/g)].map(m=>[Number(m[1]),Number(m[2])]);
}
for (const [t, data] of Object.entries(trials)) for (const [group, row] of Object.entries(data)) {
    trace.subset.value = group;
    trace.time.value = t;
    trace.time.onchange();
    assert.deepEqual(fractions(trace.weak), ['live','target','other','matched','fixed1'].map(
        key=>[row.arms[key].resolved,row.draws]));
}
for (const size of ['both','4','8']) for (const method of ['reset','natural']) {
    trace.size.value = size;
    trace.method.value = method;
    trace.method.onchange();
    const selected = replay.filter(r=>size==='both'||String(r.legs)===size);
    assert.deepEqual(fractions(trace.memory), selected[0].washes.map((_,i)=>[
        selected.reduce((n,r)=>n+r.washes[i].read[method][1].pairs,0),
        selected.reduce((n,r)=>n+r.pairs,0)
    ]));
}
console.log('PASS intervention and memory comparisons for all menu settings');

const latin = '../../../results/geometry_of_number/universes/';
const tablesPanel = figure(latin + 'comparison').elements;
for (const [mode, panelKey, reader] of [
    ['memory','memory','reset'], ['natural','memory','natural'], ['fixed','memory','frozen'],
    ['shuffled','memory','shuffle'], ['joint','joint','live'], ['simultaneous_fixed','joint','frozen']
]) {
    const cases = JSON.parse(readFileSync(new URL(latin+panelKey+'/report.json', import.meta.url),'utf8'));
    for (const test of cases) {
        tablesPanel.mode.value = mode;
        tablesPanel.size.value = String(test.n);
        tablesPanel.size.onchange();
        assert.deepEqual(fractions(tablesPanel.plot),
            ['two','closed','xor','trade','cyclic','broken'].map(key => {
                const result = test.scores[key][reader];
                return [result.correct,result.questions];
            }));
    }
}
console.log('PASS all matched-table charts against both parallel reports');

const responsePath = '../../../results/geometry_of_number/response/';
const demo = figure(responsePath + 'comparison');
const ui = demo.elements;
const readPanel = name => JSON.parse(readFileSync(
    new URL(responsePath+name+'/report.json',import.meta.url),'utf8'));
const history = readPanel("capacity");
for (const [load, {live}] of Object.entries(history.loads)) {
    assert(ui.loads.innerHTML.includes('<b>'+live.correct+'/'+live.questions+'</b>'));
    assert(ui.loads.innerHTML.includes('title="'+live.ordered+' of '+live.questions+' correct in order"'));
}
for (const [gap, panel] of Object.entries(readPanel('dimensions').gaps)) {
    ui.gap.value = gap;
    for (const [arm, metric] of Object.entries(panel.metrics)) {
        ui.arm.value = arm;
        ui.arm.onchange();
        assert(ui.verdict.textContent.includes(metric.correct+' / 12 trials. '+metric.ties+' abstentions.'));
        assert(!ui.turn.innerHTML.includes('NaN'));
        const pair = Array.from(demo.run('d.gaps[el("gap").value][el("arm").value].values'));
        if (arm==='live') {
            assert(pair[0]>0 && pair[1]<0 && Math.abs(pair[0]+pair[1])<1e-12);
            assert(Math.abs(pair[0]-metric.min_margin)<1e-12);
        }
        if (arm==='symmetric_k') assert(pair.every(x=>Math.abs(x)<1e-12));
    }
}
const inverse = readPanel('inversion').panels;
for (const mode of ['reset','forecast','edited','natural']) {
    ui.rule.value = mode;
    ui.rule.onchange();
    const counts = Array.from(ui.outcomes.innerHTML.matchAll(/<b>([\d ·]+)<\/b>/g), m => m[1]);
    assert.deepEqual(counts, ['mixed','circle','left','right'].map(key => {
        const {observed,forecast} = inverse[key];
        const a = observed[mode];
        return (a ? [a.products,a.selected_inverse_only,a.ties] :
                    [forecast.both+forecast.forward,forecast.inverse,forecast.tie]).join(' · ');
    }));
}
console.log('PASS orientation, memory and inversion figures against the three independent reports');

{
    const root = '../../../results/geometry_of_number/directional/';
    const {elements: ui} = figure(root + 'comparison');
    const report = JSON.parse(readFileSync(new URL(root + 'run/report.json', import.meta.url), 'utf8'));
    for (const [wait, section] of Object.entries(report)) {
        ui.wait.value=wait;
        for (const [eps, groups] of Object.entries(section.sweep)) {
            ui.eps.value=eps;
            for (const view of [0,1,2,3,4]) {
                ui.view.value=String(view);
                ui.view.onchange();
                const cells = Array.from(ui.rows.innerHTML.matchAll(/<strong>(\d+\/\d+)<\/strong>/g), m=>m[1]);
                const expected = ['apart','shared','repeat_same','repeat_opposed'].flatMap(name => {
                    const r = groups[name];
                    const n = section.groups[name].histories * ([2,4].includes(view) ? 32 : 1);
                    return [r.guaranteed, r.known_site, r.sampled.live, r.alone, r.sampled.sum][view]
                        .map(hit=>hit+'/'+n);
                });
                assert.deepEqual(cells,expected);
            }
        }
    }
    console.log('PASS all 80 two-turn views against the R-U6 report');
}

{
    const root = '../../../results/geometry_of_number/turn_code/';
    const {elements: ui} = figure(root + 'comparison');
    const report = JSON.parse(readFileSync(new URL(root + 'run/report.json', import.meta.url), 'utf8'));
    for (const [name, record] of Object.entries(report.cases)) {
        ui.setting.value=name;
        ui.setting.onchange();
        const counts = Array.from(ui.counts.innerHTML.matchAll(/<b>(\d+)\/12<\/b>/g), m=>Number(m[1]));
        assert.deepEqual(counts,[record.totals.exact,record.totals.robust,record.totals.local_robust]);
        const states = Array.from(ui.rows.innerHTML.matchAll(/>(Robust|At risk|Wrong|Tie)<\/span>/g),m=>m[1]);
        assert.deepEqual(states,record.rows.slice(0,4).map(r=>r.robust?'Robust':r.hit?'At risk':r.guess===-1?'Tie':'Wrong'));
    }
    console.log('PASS all hidden waits and strength contrasts against R-U7');
}

{
    const {elements, run} = figure('packed');
    let shared=0,extra=0;
    for (let a=1;a<=15;a++) for (let b=a;b<=15;b++) {
        const [x,y]=run('products('+a+','+b+')');
        const count=(k,j)=>Math.floor(k / (2**j)) % 2;
        const first=[0,1,2,3].every(i=>count(a,i)+count(b,i)<2);
        const second=[0,2].every(i=>count(a,i)+count(b,i)+2*(count(a,i+1)+count(b,i+1))<4);
        assert.equal(x,first?a+b:0);
        assert.equal(y,second?a+b:0);
        if(x) { assert.equal(y,x); shared++; }
        if(x!==y)extra++;
    }
    assert.equal(shared,25);assert.equal(extra,11);
    elements.both.onclick();
    assert.match(elements.decision.textContent,/Both inventories return C/);
    elements.carry.onclick();
    assert.match(elements.decision.textContent,/answer of B/);
    console.log('PASS all 120 symbol pairs over both complete inventories');
}

{
    const folder = '../../../results/geometry_of_number/second_probe/';
    const ui = figure(folder+'comparison');
    const r = JSON.parse(readFileSync(new URL(folder+'run/report.json', import.meta.url),'utf8'));
    assert.deepEqual(Array.from(ui.run('data.counts')),['repeat','probe'].flatMap(k=>
        [r.totals[k].complete.length,r.bounds[k].maximum]));
    const pairs=JSON.parse(ui.run('JSON.stringify(data.pairs)'));
    assert.equal(pairs.length,r.bounds.repeat.conflicts.length);
    assert.equal(ui.elements.pair.children.length,pairs.length);
    for (const [index,pair] of pairs.entries()) {
        const entry = r.bounds.repeat.conflicts.find(e=>
            e.waits.every((w,i)=>w===16*pair[i][0]));
        assert.deepEqual(pair,[entry.left,entry.right].map(id=>{
            const {wait,truth,y,z}=r.rows[id];
            return [wait/16,truth,y,z];
        }));
        ui.elements.pair.value=String(index);
        ui.elements.pair.onchange();
        const verdicts=ui.elements.detail.innerHTML.match(/Separated|Overlap possible/g);
        assert.deepEqual(verdicts,[2,3].map(k=>Math.abs(pair[0][k]-pair[1][k])>.002?'Separated':'Overlap possible'));
    }
    console.log('PASS second-probe graph and every repeat conflict against R-U8');
}

{
    const {elements,run}=figure('question');
    for (let m=1;m<=15;m++) {
        elements.ask.value=String(m);
        elements.ask.onchange();
        const replies=Array.from(run('keys.map(k=>square(k,'+m+'))'));
        const size=m.toString(2).replaceAll('0','').length;
        assert.equal(replies.filter(Boolean).length,[0,6,2,0,0][size]);
        for(const reply of new Set(replies)) {
            elements.reply.value=String(reply);
            elements.reply.onchange();
            assert.equal(elements.verdict.textContent.startsWith('Only the packed'),reply!==0);
            assert.equal(elements.verdict.textContent.includes('only possible ingredient set'),reply!==0&&size===2);
            if(reply)assert.equal(reply&m,0);
        }
    }
    console.log('PASS all questions and replies across 12 possible packings');
}

{
    const {elements,run}=figure('followup');
    const names=JSON.parse(run('JSON.stringify(worlds.map(name))'));
    assert.equal(new Set(names).size,13);
    const counts=[0,0];
    for(let i=0;i<13;i++) {
        elements.world.value=String(i);
        elements.world.onchange();
        for(let adaptive=0;adaptive<2;adaptive++){
            const out=JSON.parse(run('JSON.stringify(solve(worlds['+i+'],'+adaptive+'))'));
            assert.equal(out.next,adaptive && out.reply==='B'?'C':'B');
            const matches=names.filter(k=>{
                const value=c=>k.split(' · ').find(s=>s.startsWith(c+'²='))?.at(-1)||'—';
                return value('A')===out.reply && value(out.next)===out.last;
            });
            assert.equal(out.candidates.length,matches.length);
            if(matches.length===1) counts[adaptive]++;
            assert(matches.includes(names[i]));
            if(i===12)assert(matches.length>1);
        }
    }
    assert.deepEqual(counts,[6,8]);
    console.log('PASS fixed and conditional questions and abstentions across all 13 worlds');
}

{
    const dir='../../../results/geometry_of_number/strength_time/';
    const saved = name=>JSON.parse(readFileSync(new URL(dir+name+'.json',import.meta.url),'utf8'));
    const report=saved('run/report');
    const {elements,run}=figure(dir+'comparison');
    const data=JSON.parse(run('JSON.stringify(data)'));
    assert.deepEqual(data.waits,[...new Set(report.cells.map(c=>c.wait))]);
    for(const panel of ['changed','pooled']) {
        elements.panel.value=panel;
        elements.panel.onchange();
        const cells=report.cells.filter((c,i)=>panel==='pooled'||i<9||i>=18);
        for (const {value:arm} of elements.arm.children) {
            elements.arm.value=arm;
            elements.arm.onchange();
            const scores=report[panel].scores[arm], best=report[panel].bounds[arm].maximum;
            assert.deepEqual(data.panels[panel][arm],[scores.cells.length,best,scores.clean,scores.robust]);
            const shown=Array.from(elements.grid.innerHTML.matchAll(/class="cell \w+">(\d+)</g),m=>Number(m[1]));
            assert.deepEqual(shown,cells.map(c=>c.scores[arm].robust));
            assert(elements.ceiling.textContent.includes('Ceiling '+best+'/'+cells.length));
        }
    }
    const quiet=figure(dir+'quiet'), raw=saved('quiet');
    assert.equal(quiet.elements.wait.children.length,7);
    for(const {value} of quiet.elements.wait.children){
        quiet.elements.wait.value=value;
        quiet.elements.wait.onchange();
        const group=raw.rows.filter(r=>r.cue===0&&r.mode==='live'&&r.offset===Number(value));
        assert.equal(group.length,3);
        const bars=Array.from(quiet.elements.bars.innerHTML.matchAll(/class="val">([\d.]+)</g),m=>m[1]);
        assert.deepEqual(bars,group.flatMap(r=>[r.early.toFixed(7),r.late.toFixed(7)]));
        assert(quiet.elements.result.textContent.includes((group[0].early/group[2].early).toFixed(3)));
    }
    console.log('PASS every strength comparison and solitary control against the saved rows');
}

{
    const dir='../../../results/geometry_of_number/offset_probe/';
    const {elements,run}=figure(dir+'comparison');
    const report=JSON.parse(readFileSync(new URL(dir+'run/report.json',import.meta.url),'utf8'));
    const pairs=JSON.parse(run('JSON.stringify(data.pairs)'));
    assert.equal(pairs.length,14);
    for(const p of pairs) {
        const rows=report.rows.live.filter(r=>r.wait===p.wait&&r.birth===p.birth&&r.kind==='early').reverse();
        assert.deepEqual(p.y,rows.map(r=>r.y));
        assert.deepEqual(p.z,rows.map(r=>r.z));
        assert.equal(p.truth,rows[1].H);
        assert.equal(p.prediction,rows[1].read.clean.local.value);
        elements.birth.value=p.birth;
        elements.wait.value=String(p.wait);
        for (const [i,eps] of [0,.0001,.001].entries()) {
            elements.precision.value=String(i);
            elements.precision.onchange();
            assert.equal(elements.detail.innerHTML.includes('Indistinguishable'),
                ['y','z'].every(k=>Math.abs(rows[0][k]-rows[1][k])<=2*eps));
            assert(elements.detail.innerHTML.includes(p.prediction.toFixed(6)));
        }
    }
    const panels=report.results.live;
    const expected=['early','late','active','retrospective'].flatMap(k=>
        ['clean','precise','primary'].map(e=>panels[k][e].arms.local.protected+'/'+panels[k][e].n));
    assert.deepEqual(Array.from(elements.body.innerHTML.matchAll(/>(\d+\/\d+)</g),m=>m[1]),expected);
    console.log('PASS 42 external measurement views and all protected counts');
}

{
    const {buttons,elements,run}=figure('../../../results/geometry_of_number/primes/depth/paths');
    assert.equal(buttons.length,4);
    for (const [i,b] of buttons.entries()){
        b.onclick();
        const expected = [[0,0],[0,0],[6,8],[13,13]][i];
        for(const [j,k] of ['fixed','adaptive'].entries()){
            const groups=Array.from(run('data.'+k+'['+i+'].classes'));
            assert.equal(groups.reduce((a,b)=>a+b),13);
            assert.equal(Math.max(...groups),[13,7,3,1][i]);
            assert.equal(groups.filter(g=>g===1).length,expected[j]);
            assert(elements.out.innerHTML.includes(expected[j]+'/13'));
        }
    }
    console.log('PASS all four question budgets and both plans across the finite family');
}

{
    const root='../../../results/geometry_of_number/role_blind/';
    const {elements,run}=figure(root+'comparison');
    const {totals}=JSON.parse(readFileSync(new URL(root+'run/report.json', import.meta.url)));
    assert.equal(elements.size.value,'7');
    for(const d of [4,5,6,7]){
        elements.size.value=String(d);
        elements.size.onchange();
        const sections=elements.plot.innerHTML.split('<section>').slice(1);
        assert.equal(sections.length,3);
        for(const [i,section] of sections.entries()){
            const t=totals[d+'_'+(i+1)];
            const {correct,total}=t.held.live;
            const bad=t.invalid.live;
            assert.deepEqual(Array.from(run('data['+d+']['+i+']')), [correct,total,bad.wrong,bad.total]);
            for(const [a,b] of [[correct,total],[bad.wrong,bad.total]]){
                assert(section.includes(a+' of '+b+'"'));
                assert(section.includes('>'+ (100*a/b).toFixed(1)+'%</b>'));
            }
        }
    }
    console.log('PASS genuine and incompatible pairs at all twelve table sizes and budgets');
}

{
    const root='../../../results/geometry_of_number/compatibility';
    const {elements,run}=figure(root+'/comparison');
    const report=dir=>JSON.parse(readFileSync(new URL(dir+'/run/report.json',import.meta.url)));
    const {cases,change}=report(root).pooled;
    const t=report(root+'_tie').primary;
    for(let i=0;i<5;i++){
        elements.view.value=String(i);
        elements.view.onchange();
        const k=cases['ordinary'+(i+1)];
        const values=i<3?[k.genuine,k.offered_true,k.correct,k.offered_false,k.false]:
            i===3?['total','both','fixed','swapped','identical'].map(name=>change.A[name]+change.B[name]):
            [t.total,t.selected,t.arbitrary,t.first,t.second];
        assert.deepEqual(Array.from(run(i<3?'data.ordinary['+i+']':i===3?'data.change':'data.fresh')),values);
        for(const value of values)assert(elements.out.innerHTML.includes(value.toLocaleString('en-US')));
    }
    console.log('PASS ordinary eligibility, switched worlds and tie-conditioned comparisons');
}

{
    const {elements} = figure('../../../results/geometry_of_number/ask_once/comparison');
    for (const orientation of ['0', '1']) {
        elements.orientation.value = orientation;
        elements.orientation.onchange();
        assert.equal(elements.quiet.textContent, orientation === '0' ? 'CD · settled' : 'Tie · unresolved');
        assert.equal(elements.extreme.textContent, 'CD · settled');
        assert(elements.bars.innerHTML.includes(orientation === '0' ? '1.41' : '21.60'));
        for (const group of ['AC','AD','BC','BD','CD']) {
            elements.group.value = group;
            elements.group.onchange();
            for (const bit of ['0', '1']) {
                elements.reply.value = bit;
                elements.reply.onchange();
                const forecast = group !== 'CD' ? 'must abstain' :
                    bit === orientation ? 'Both allow the target' : 'Both forbid the target';
                assert(elements.explain.textContent.includes(forecast));
            }
        }
    }
    console.log('PASS question reversal, pulse rankings and both replies to every balanced question');
}

{
    const {elements} = figure('../../../results/geometry_of_number/discover/comparison');
    const n = [[8,7,16], [8,8,16], [16,15,32], [32,31,64]];
    for(let clues=0;clues<4;clues++){
        elements.clues.value=String(clues);
        elements.clues.onchange();
        for(let family=0;family<3;family++){
            elements.family.value=String(family);
            elements.family.onchange();
            const good=clues<2 && family<2;
            assert.equal(elements.worlds.textContent,n[clues][family]);
            assert.equal(elements.result.textContent.startsWith('Ask.'),good);
            assert.equal(elements.reading.textContent.includes('requests'),good || family===1);
            const values=Array.from(elements.chart.innerHTML.matchAll(/>(\d+)<\/span>/g),m=>Number(m[1]));
            assert.equal(values.reduce((s,v)=>s+v,0),n[clues][family]);
            assert.equal(values.length,good?2:4);
        }
    }
    console.log('PASS all loop histories, assumption switches, signals and refusal cases');
}

{
    const {elements, run} = figure('../../../results/geometry_of_number/unknown_rules/comparison');
    assert.equal(run('rows.length'), 7);
    assert.equal(elements.budget.value, '6');
    assert.match(elements.chance.textContent, /74.7%/);
    for(const [i,n] of [1,4,6,8,12,16,17].entries()){
        elements.budget.value=String(n);
        elements.budget.onchange();
        assert.equal(run('rows['+i+'].tags.unique'),[0,0,9,14,15,15,15][i]);
        assert.equal(run('rows['+i+'].free.unique'),[0,0,12,4,0,0,0][i]);
        assert.match(elements.story.textContent,n<6?/Several/:n<12?/32 unseen/:/No parity/);
        assert.equal((elements.grid.innerHTML.match(/<b class=/g)||[]).length,210);
    }
    assert.match(elements.chance.textContent,/0.005%/);
    console.log('PASS constrained and free fits, sample sizes and conditional probabilities');
}

{
    const {elements, run} = figure('../../../results/geometry_of_number/exception/comparison');
    assert.match(elements.rows.innerHTML, /6\.903/);
    for (const arm of ['uniform','walk']) for (const mode of ['expected','actual']) {
        elements.arm.value = arm;
        elements.arm.onchange();
        elements.mode.value = mode;
        elements.mode.onchange();
        for (let b = 1; b <= 15; ++b) {
            elements.budget.value = String(b);
            elements.budget.oninput();
            const values = Array.from(elements.rows.innerHTML.matchAll(/>([\d.]+)%<\/span>/g), m => +m[1]);
            assert.equal(values.length, 6);
            assert.equal(elements.count.textContent, b+' of 15');
            if (arm==='uniform' && mode==='expected') {
                assert(values.every(v => Math.abs(v - 100*b/15) < .051));
            }
            if (b===15) assert(values.every(v=>v===100));
            if (arm==='walk' && b===1) assert.equal(values[0],mode==='expected'?11.1:12.1);
        }
        assert.equal(run('series.'+arm+'.live.'+mode+'[1].length'),15);
    }
    console.log('PASS search costs, observation regimes, ranking modes and question budgets');
}

{
    const {elements, run} = figure('../../../results/geometry_of_number/hidden_source/comparison');
    for (const strength of ['strong','weak']) for (const source of ['all','near','far','uniform']) {
        elements.strength.value = strength;
        elements.strength.onchange();
        elements.source.value = source;
        elements.source.onchange();
        assert.equal((elements.rows.innerHTML.match(/class="row /g)||[]).length, 8);
        if (source==='all') {
            assert.match(elements.summary.textContent, strength==='strong'?/1073 of 1080/:/298 of 720/);
            assert.match(elements.summary.textContent, strength==='strong'?/7\.209/:/7\.895/);
        }
        if (source==='uniform') assert.equal((elements.rows.innerHTML.match(/>0\.000</g)||[]).length,8);
        assert(run('methods.every(([m])=>{const k=data[get("strength").value][m][get("source").value];'+
                   'const g=(8-k.conditional)*45;return g>=-25 && g<=75;})'));
    }
    console.log('PASS hidden guide recognition and search savings across both panels');
}
