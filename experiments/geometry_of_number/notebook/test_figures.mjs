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
        return elements[id] ??= element();
    }};
    const context = vm.createContext({document, requestAnimationFrame() {}, cancelAnimationFrame() {}});
    const run = source => vm.runInContext(source, context);
    run(html.split('<script>')[1].split('</script>')[0]);
    return {elements, run};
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
