// A DOM behavior harness; no browser, network, packages or layout claims.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
if(!process.argv[2])throw new Error('Usage: node check_review_pages_ui.cjs <generated evidence.html>');
const html=fs.readFileSync(process.argv[2],'utf8');
const payload=html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),nodes={};
class Element{
 constructor(tag){this.tag=tag;this.children=[];this.listeners={};this._text='';this._value=null;}
 set textContent(value){this._text=String(value);this.children=[];}
 get textContent(){return this._text+this.children.map(child=>child.textContent).join('');}
 get options(){return this.children.filter(child=>child.tag==='option');}
 set value(value){this._value=String(value);}
 get value(){return this._value===null?(this.options[0]?.value||''):this._value;}
 append(...children){this.children.push(...children);}
 replaceChildren(...children){this.children=children;this._text='';}
 addEventListener(event,callback){this.listeners[event]=callback;}
 fire(event){assert.ok(this.listeners[event]);this.listeners[event]();}
}
for(const id of ['game','variant','cut','content','data','generation'])nodes[id]=new Element(['game','variant','cut'].includes(id)?'select':'div');
nodes.data.textContent=payload;
const document={getElementById:id=>nodes[id],createElement:tag=>new Element(tag)};
vm.runInNewContext(script,{document,JSON});
assert.equal(nodes.game.options.length,data.games.length);
assert.equal(nodes.variant.options.length,data.variants.length);
assert.equal(nodes.variant.value,data.initial_variant||data.variants[1]||data.variants[0]);
let checked=0;
for(const game of data.games){
 nodes.game.value=game.appid;nodes.game.fire('change');
 for(const name of data.variants){
  nodes.variant.value=name;nodes.variant.fire('change');
  const variant=game.variants[name];
  for(const k of data.configuration.clusters){
   nodes.cut.value=k;nodes.cut.fire('change');
   assert.ok(nodes.content.textContent.includes(game.title));
   const cut=variant.cuts[String(k)],sections=nodes.content.children.filter(child=>child.tag==='section');
   if(!cut){assert.equal(sections.length,0);assert.ok(nodes.content.textContent.includes('No supported proposal'));assert.equal(nodes.content.children.filter(child=>child.tag==='article').length,variant.units.length);assert.ok(nodes.content.textContent.includes(variant.units[0].body));continue;}
   assert.equal(sections.length,cut.clusters.length);
   cut.clusters.forEach((cluster,index)=>{
    assert.equal(sections[index].children.filter(child=>child.tag==='article').length,cluster.examples.length);
    assert.ok(sections[index].textContent.includes(cluster.unique_source_reviews+' distinct source review(s)'));
    for(const example of cluster.examples)assert.ok(sections[index].textContent.includes(variant.units[example.unit_index].body));
   });
   const all=nodes.content.children.find(child=>child.tag==='details');
   assert.equal(all.children.filter(child=>child.tag==='article').length,variant.units.length);
   checked++;
  }
 }
}
console.log(`Page viewer behavior passed: ${data.games.length} games, ${checked} game/variant/cut cases, source counts, evidence, nearest units and all-unit inspection.`);
