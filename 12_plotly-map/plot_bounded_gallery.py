#!/usr/bin/env python3
"""Scientific overview of all full-bank seeds, using saved coordinates without fitting again."""
import argparse
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='bounded-mpl-'));os.environ.setdefault('XDG_CACHE_HOME',tempfile.mkdtemp(prefix='bounded-xdg-'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(base):
 d=json.loads((base/'analysis/metrics.json').read_bytes());games=d['games'];apps=[g['appid'] for g in games];families=list(dict.fromkeys(f for g in games for f in g['families']));colors=['#56c4af','#efa751','#9699ed','#ed8aa0','#55bce0','#cf9ce8','#a8cc71','#e17d61','#87969d'];palette=dict(zip(families,colors));seeds=d['umap_seeds'];fig,axes=plt.subplots(len(seeds),2,figsize=(18,4.2*len(seeds)),squeeze=False)
 for row,seed in enumerate(seeds):
  for col,mode in enumerate(['whole','sections']):
   f=next(f for f in d['frames'] if f['group']=='full' and f['seed']==seed and f['mode']==mode);ax=axes[row,col]
   for family in families:
    indices=[i for i,g in enumerate(games) if g['families'][0]==family]
    ax.scatter([f['coordinates'][i][0] for i in indices],[f['coordinates'][i][1] for i in indices],s=35,c=palette[family],edgecolors='#27404d',linewidths=.5,label=family.replace('_',' '))
   for i,g in enumerate(games):
    if g['anchor']:
     x,y=f['coordinates'][i];ax.annotate(g['title'],(x,y),xytext=(4,3),textcoords='offset points',fontsize=7,alpha=.9)
   ax.set_title(f'{d["modes"][mode]} · seed {seed}\nOriginal top-5 neighbors retained: {f["metrics"]["5"]["preservation"]["mean"]:.1%}',fontsize=11)
   ax.set_xticks([]);ax.set_yticks([]);ax.margins(.15)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=10)
 fig.suptitle('Matched game maps across seeds\nCompare neighborhoods within each panel; coordinates and axes are independent.',fontsize=16)
 fig.tight_layout(rect=(0,.055,1,.96));out=base/'report';out.mkdir(exist_ok=True);fig.savefig(out/'seed-gallery.png',dpi=150);plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();plot(a.base.resolve())
