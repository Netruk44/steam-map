// Script behavior checks only: no browser, network, packages, or visual layout.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
if(!process.argv[2])throw new Error('Usage: node check_cluster_diagnostics_ui.cjs <generated diagnostics index.html>');
const html=fs.readFileSync(process.argv[2],'utf8');
const payload=html.match(/<script id="diagnostic-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),nodes={};
class Element{
 constructor(tag){this.tag=tag;this.children=[];this.listeners={};this._text='';this._value=null;}
 set id(value){this._id=value;nodes[value]=this;} get id(){return this._id;}
 set textContent(value){this._text=String(value);this.children=[];}
 get textContent(){return this._text+this.children.map(child=>child.textContent).join('');}
 get options(){return this.children.filter(child=>child.tag==='option');}
 get value(){if(this.tag!=='select')return this._value||'';if(this._value===null)return this.options.length?this.options[0].value:'';return this.options.some(option=>option.value===this._value)?this._value:'';}
 set value(value){this._value=String(value);}
 append(...children){this.children.push(...children);}
 replaceChildren(...children){this.children=children;this._text='';if(this.tag==='select')this._value=null;}
 addEventListener(name,callback){this.listeners[name]=callback;}
 setAttribute(name,value){this[name]=value;}
 click(){this.listeners.click();}
 fire(name){assert.ok(this.listeners[name]);this.listeners[name]();}
}
for(const id of ['diagnostic-data','backend','variant-label','search','k','status-filter','group-filter','sort','games','list-count','game','cards','totals','provenance']){const node=new Element(['backend','k','status-filter','group-filter','sort'].includes(id)?'select':'div');node.id=id;}
function option(id,value){const node=new Element('option');node.value=value;nodes[id].append(node);}
for(const value of ['rejected','retained','not_attempted','all'])option('status-filter',value);
for(const value of ['anchors','balanced','tiny','title'])option('sort',value);
option('group-filter','all');nodes['diagnostic-data'].textContent=payload;
const document={getElementById:id=>nodes[id],createElement:tag=>new Element(tag)};
vm.runInNewContext(script,{document,console,JSON});
const active=()=>data.variants?data.variants.find(variant=>variant.name===nodes.backend.value):data;
const eligible=(status,k,group='all')=>active().games.filter(game=>{
 const cut=game.cuts[k],state=!cut.attempted?'not_attempted':cut.fallback_reason?'rejected':'retained';
 return (status==='all'||state===status)&&(group==='all'||game.groups.includes(group));
});
const selectedGame=()=>{const button=nodes.games.children.find(button=>button['aria-current']==='true');assert.ok(button);return active().games.find(game=>button.children[1].textContent.startsWith(game.appid+' · '));};
const tabs=()=>nodes.game.children.find(child=>child.className==='tabs');
assert.equal(nodes.games.children.length,eligible(data.initial_status||'rejected',String(data.cluster_counts[0])).length);
if(nodes.games.children.length){
 const game=selectedGame(),cut=game.cuts[nodes.k.value];
 const pairCount=(data.pairs||[]).filter(pair=>pair.appid===game.appid).length;
 assert.equal(nodes.cards.children.length,cut.proposed.length+pairCount);
 assert.ok(cut.proposed.length>1);
 for(const [index,cluster] of [...cut.proposed].sort((a,b)=>a.count-b.count||a.cluster-b.cluster).entries()){
  assert.equal(nodes.cards.children[index].children.filter(child=>child.className==='review').length,(cluster.display_examples||cluster.examples).length);
  if(cluster.count<=data.selection.all_small)assert.equal(cluster.examples.length,cluster.count);
 }
 tabs().children[1].click();assert.equal(nodes.cards.children.length,cut.retained.length+pairCount);
 tabs().children[0].click();assert.equal(nodes.cards.children.length,cut.proposed.length+pairCount);
}
nodes['status-filter'].value='retained';nodes['status-filter'].fire('change');
assert.equal(nodes.games.children.length,eligible('retained',nodes.k.value).length);
nodes['status-filter'].value='not_attempted';nodes['status-filter'].fire('change');
assert.equal(nodes.games.children.length,eligible('not_attempted',nodes.k.value).length);
if(nodes.games.children.length){assert.ok(nodes.game.textContent.includes('No subdivision was attempted'));assert.equal(tabs().children[0].disabled,true);assert.equal(nodes.cards.children.length,1);}
nodes['status-filter'].value='all';nodes['status-filter'].fire('change');
assert.equal(nodes.games.children.length,active().games.length);
nodes.search.value='A-search-with-no-title-999999999';nodes.search.fire('input');
assert.equal(nodes.games.children.length,0);assert.ok(nodes.game.textContent.includes('No matching games'));
nodes.search.value='';nodes.search.fire('input');
if(nodes['group-filter'].options.some(option=>option.value==='anchors')){nodes['group-filter'].value='anchors';nodes['group-filter'].fire('change');assert.equal(nodes.games.children.length,eligible('all',nodes.k.value,'anchors').length);}
for(const k of data.cluster_counts){nodes.k.value=k;nodes.k.fire('change');assert.equal(nodes.games.children.length,eligible('all',String(k),nodes['group-filter'].value).length);}
for(const sort of ['balanced','tiny','title']){nodes.sort.value=sort;nodes.sort.fire('change');}
if(data.variants){for(const variant of data.variants){nodes.backend.value=variant.name;nodes.backend.fire('change');assert.equal(nodes.games.children.length,eligible('all',nodes.k.value,nodes['group-filter'].value).length);}}
console.log(`Diagnostic viewer behavior passed: ${data.games.length} games, proposed/retained tabs, tiny-cluster evidence, status/group/cut filters, sorting, search.`);
