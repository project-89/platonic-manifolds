// Exercise all saved times, graphs and update rules without a browser.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
const load=file=>readFileSync(new URL('../../../results/geometry_of_number/cell_selection/'+file,import.meta.url),'utf8');
const html=load('selection.html');
const report=JSON.parse(load('run/report.json'));
const controls={arm:{value:'live'},graph:{value:'cell'},time:{},tick:{value:8},bars:{}};
const document={getElementById(key){assert(html.includes('id="'+key+'"'));return controls[key];}};
runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
for(const graph of ['cell','swaps']) for(const arm of ['live','shared','frozen']){
    controls.graph.value=graph;
    controls.graph.onchange();
    controls.arm.value=arm;
    controls.arm.onchange();
    for(const [i,time] of report.times.entries()){
        controls.tick.value=i;
        controls.tick.oninput();
        assert.equal(controls.time.textContent,time);
        const groups=controls.bars.innerHTML.split('<div class="label">').slice(1);
        assert.equal(groups.length,3);
        for(const [j,mode] of ['free','balanced','opposed'].entries()){
            const row=report.cases[[graph,mode,arm].join('_')];
            for(const [key,label] of [['smooth','smooth'],['opposite','opposing'],['uniform','uniform']]){
                assert(groups[j].includes((100*row.curve[key][i]).toFixed(1)+'% '+label));
            }
            if(i===8)assert(groups[j].includes(row.wave_hits+'/16 matches'));
            else assert(!groups[j].includes('matches'));
        }
    }
}
console.log('PASS 54 interactive views across 18 cases');
