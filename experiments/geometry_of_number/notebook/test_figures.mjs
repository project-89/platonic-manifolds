// Exercise the inline arithmetic and event handlers without opening a browser.
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

function figure(name) {
    const html = readFileSync(new URL(name + '.html', import.meta.url), 'utf8');
    const elements = {};
    const document = {getElementById(id) {
        assert(html.includes('id="' + id + '"'), id);
        return elements[id] ??= {setAttribute(key, value) {this[key] = value;}};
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
