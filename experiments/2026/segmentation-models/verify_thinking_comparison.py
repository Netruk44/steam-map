#!/usr/bin/env python3
"""Replay the offline comparison audit and exercise its standalone viewer without a browser."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import tempfile

from report_thinking_comparison import ROOT, build, digest, render, require


class Content(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.append(dict(attrs)['href'])


def verify(report, node):
    report = report.resolve(strict=True)
    manifest = json.loads((report / 'manifest.json').read_bytes())
    for path, checksum in manifest['inputs'].items():
        require(digest(Path(path)) == checksum, 'Input changed: ' + path)
    for name, checksum in manifest['implementation_sha256'].items():
        require(digest(ROOT / name) == checksum, 'Reporter implementation changed')
    for name, checksum in manifest['files'].items():
        require(digest(report / name) == checksum, 'Report asset changed')
    # Full independent re-export invokes source, prompt, trace and cloud session audits again.
    with tempfile.TemporaryDirectory() as temporary:
        replay = Path(temporary) / 'report'
        data = build(replay)
        require(digest(replay / 'metrics.json') == digest(report / 'metrics.json'), 'Comparison replay differs')
        require(render(data, report) == (report / 'index.html').read_bytes().decode('utf-8'), 'HTML replay differs')
    content = Content()
    content.feed((report / 'index.html').read_bytes().decode('utf-8'))
    case_ids = {c['id'] for c in data['panel']['cases']}
    for link in content.links:
        if link.startswith('#case-'):
            require(link.removeprefix('#case-') in case_ids, 'Unknown case link')
        else:
            require((report / link).is_file(), 'Broken local link')
    checks = []
    if node:
        program = r"""
const fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const data=JSON.parse(html.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1]);
const script=html.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
class Element {
 constructor(){this.value='';this.textContent='';this.children=[];this.listeners={};}
 add(option){this.children.push(option);if(!this.value)this.value=option.value;}
 append(...values){this.children.push(...values);}
 replaceChildren(){this.children=[];}
 addEventListener(name,fn){this.listeners[name]=fn;}
}
const elements={},callbacks={};
const document={getElementById:id=>elements[id]??=(new Element()),createElement:()=>new Element(),createTextNode:text=>({textContent:text})};
elements.data=new Element();elements.data.textContent=JSON.stringify(data);
const context={document,location:{hash:''},history:{replaceState(a,b,url){context.location.hash=url;}},Option:function(text,value){this.text=text;this.value=value;},addEventListener:(name,fn)=>callbacks[name]=fn};
vm.createContext(context);vm.runInContext(script,context);
function check(condition,message){if(!condition)throw Error(message);}
for(const c of data.panel.cases){
 context.location.hash='#case-'+c.id;callbacks.hashchange();
 check(elements.case.value===c.id,'fragment did not select case');
 check(elements.source.textContent===c.text,'source text changed');
 for(const [key,v] of Object.entries(data.variants)){
  for(let i=0;i<4;i++)elements['variant-'+i].value=key;
  elements['variant-0'].listeners.change();
  const row=v.rows[c.id];
  if(row?.status==='complete'){
   check(elements['chunks-0'].children.length===row.chunks.length,'missing sections');
   const text=elements['chunks-0'].children.map(div=>div.children[1].textContent).join('');
   check(text===c.text,'displayed sections changed source');
   check(elements.agreement.textContent.startsWith('All four'),'self comparison failed');
  }else check(elements['chunks-0'].children.length===0,'failed/missing output displayed as accepted');
 }
 elements.case.value=c.id;elements.case.listeners.change();check(context.location.hash==='#case-'+c.id,'selector did not set fragment');
}
console.log(JSON.stringify({reviews:data.panel.cases.length,variants:Object.keys(data.variants).length,case_variant_combinations:data.panel.cases.length*Object.keys(data.variants).length}));
"""
        result = subprocess.run([str(node), '-e', program, str(report / 'index.html')], capture_output=True, text=True, check=True)
        checks = json.loads(result.stdout)
    result = {'status': 'verified', 'manifest_sha256': digest(report / 'manifest.json'),
              'full_artifact_and_report_replay': True, 'viewer_checks': checks,
              'ui_scope': 'Offline mocked DOM: sources, all selectors, fragments and failure displays; no visual browser QA'}
    (report / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--node', type=Path)
    args = parser.parse_args()
    verify(args.report, args.node)
