const D=JSON.parse(document.getElementById('map-data').textContent),apps=D.games.map(g=>g.appid),byApp=Object.fromEntries(D.games.map(g=>[g.appid,g]));
const $=id=>document.getElementById(id),el=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e;},pct=x=>(100*x).toFixed(1)+'%';
const families=[...new Set(D.games.flatMap(g=>g.families))],colors=['#56c4af','#efa751','#9699ed','#ed8aa0','#55bce0','#cf9ce8','#a8cc71','#e17d61','#87969d'],palette=Object.fromEntries(families.map((f,i)=>[f,colors[i%colors.length]]));
function textEscape(s){return String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');}
function table(headers,rows){const t=el('table'),h=el('tr');h.append(...headers.map(s=>el('th',s)));t.append(h);for(const row of rows){const tr=el('tr');for(const value of row){const td=el('td');td.append(typeof value==='object'?value:document.createTextNode(String(value)));tr.append(td);}t.append(tr);}return t;}
function button(app){const b=el('button',byApp[app].title);b.className='game-button';b.addEventListener('click',()=>{selectGame(app);});return b;}
function selectGame(app){$('anchor').value=String(app);history.replaceState(null,'','#game-'+app);refresh();}
for(const g of D.games)$('anchor').add(new Option((g.anchor?'★ ':'')+g.title,g.appid));
for(const side of ['left','right'])for(const m of D.methods)$(side).add(new Option(D.labels[m],m));
for(const seed of D.umap_seeds)$('seed').add(new Option('Seed '+seed,seed));for(const k of [5,10])$('k').add(new Option(k+' neighbors',k));
$('anchor').value='1366540';$('left').value='pca1/tokens';$('right').value='leace_bins/tokens';
let revision=0;
async function refresh(){const stamp=++revision,app=Number($('anchor').value),ai=apps.indexOf(app),seed=Number($('seed').value),k=$('k').value,choices={left:$('left').value,right:$('right').value},tasks=[];
 $('detail').textContent=byApp[app].title+' · '+byApp[app].selected_reviews+' matched reviews · '+(D.correction_evaluation_games.includes(app)?'held out from correction/probe fitting':'included in correction/probe fitting')+'. Yellow: selected · blue: neighbor in both · green: original only · orange: map only.';
 $('original').replaceChildren();$('mapped').replaceChildren();$('map-metrics').replaceChildren();
 for(const side of ['left','right']){const method=choices[side],f=D.frames.find(f=>f.method===method&&f.seed===seed),rankings=D.rankings[method],original=rankings.neighbors[k][ai],mapped=f.neighbors[k][ai],scores=rankings.cosines[ai];
  const col=el('div');col.append(el('h3',D.labels[method]),table(['Rank','Original-space neighbor','Cosine'],original.map((a,i)=>[i+1,button(a),scores[apps.indexOf(a)].toFixed(4)])));$('original').append(col);
  const fullOrder=apps.filter(a=>a!==app).sort((a,b)=>scores[apps.indexOf(b)]-scores[apps.indexOf(a)]||a-b);const selected=D.frames.filter(f=>f.method===method);
  const mc=el('div');mc.append(el('h3','Displayed neighbors'),table(['Rank','Game','Original rank','Across seeds'],mapped.map((a,i)=>[i+1,button(a),fullOrder.indexOf(a)+1,pct(selected.filter(frame=>frame.neighbors[k][ai].includes(a)).length/selected.length)])));$('mapped').append(mc);
  const summary=el('div');summary.className='card';summary.append(el('p','Anchor top-'+k+' preserved: '+pct(f.metrics[k].per_game[ai])+' · map-wide: '+pct(f.metrics[k].preservation)),el('p','Trustworthiness: '+f.metrics[k].trustworthiness.toFixed(4)));$('map-metrics').append(summary);
  const os=new Set(original),ms=new Set(mapped),line=apps.map(a=>a===app?'#f9dc65':os.has(a)&&ms.has(a)?'#74b9ff':os.has(a)?'#69dc94':ms.has(a)?'#fa9b63':'#314b5e');
  const trace={type:'scatter',mode:'markers+text',x:f.coordinates.map(v=>v[0]),y:f.coordinates.map(v=>v[1]),customdata:apps,text:apps.map(a=>a===app||os.has(a)||ms.has(a)?textEscape(byApp[a].title):''),textposition:'top center',textfont:{size:10,color:'#d7e4ef'},hovertext:apps.map(a=>textEscape(byApp[a].title)),hovertemplate:'%{hovertext}<extra></extra>',marker:{color:apps.map(a=>palette[byApp[a].families[0]]),size:apps.map(a=>a===app?16:10),line:{color:line,width:apps.map(a=>a===app||os.has(a)||ms.has(a)?3:1)}}};
  tasks.push(Plotly.react('map-'+side,[trace],{title:{text:D.labels[method],font:{size:15}},paper_bgcolor:'#0b141a',plot_bgcolor:'#0f1a24',font:{color:'#d9e6f2'},margin:{l:20,r:20,t:50,b:20},hovermode:'closest',dragmode:'pan',showlegend:false,xaxis:{showticklabels:false,zeroline:false,showgrid:false},yaxis:{showticklabels:false,zeroline:false,showgrid:false},uirevision:side+'-'+method+'-'+seed},{responsive:true,scrollZoom:true,displaylogo:false}));
 }
 await Promise.all(tasks);if(stamp!==revision)return;for(const side of ['left','right']){const plot=$('map-'+side);if(!plot.clickBound){plot.on('plotly_click',event=>{const other=event.points?.[0]?.customdata;if(byApp[other])selectGame(other);});plot.clickBound=true;}}
}
function hash(){const match=location.hash.match(/^#game-(\d+)$/);if(match&&byApp[match[1]])$('anchor').value=match[1];refresh();}
for(const id of ['anchor','left','right','seed','k'])$(id).addEventListener('change',()=>{history.replaceState(null,'','#game-'+$('anchor').value);refresh();});addEventListener('hashchange',hash);hash();
