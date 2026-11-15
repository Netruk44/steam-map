#!/usr/bin/env python3
"""Scientific gallery of independently fitted maps; never align or compare coordinates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='suppressed-mpl-'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(base):
    source=base/'analysis/results.json';data=json.loads(source.read_bytes());games=data['games']
    methods=['pca1/tokens','length_full/tokens','length_regression/tokens','leace_bins/tokens']
    labels=['Previous PCA pages','Projection-ordered pages','Regression-ordered pages','LEACE-ordered pages']
    families=list(dict.fromkeys(g['families'][0] for g in games));colors=['#56c4af','#efa751','#9699ed','#ed8aa0','#55bce0','#cf9ce8','#a8cc71','#e17d61','#87969d'];palette=dict(zip(families,colors))
    fig,axes=plt.subplots(len(data['umap_seeds']),len(methods),figsize=(24,21),squeeze=False)
    for ri,seed in enumerate(data['umap_seeds']):
        for ci,method in enumerate(methods):
            frame=next(f for f in data['frames'] if f['method']==method and f['seed']==seed);ax=axes[ri,ci]
            for family in families:
                indices=[i for i,g in enumerate(games) if g['families'][0]==family]
                ax.scatter([frame['coordinates'][i][0] for i in indices],[frame['coordinates'][i][1] for i in indices],s=27,c=palette[family],edgecolors='#314b5e',linewidths=.4,label=family.replace('_',' '))
            for i,g in enumerate(games):
                if g['appid'] in [240,413150,526870,1366540,1472660,832720,3240220]:
                    ax.annotate(g['title'],frame['coordinates'][i],xytext=(3,3),textcoords='offset points',fontsize=6)
            ax.set_title(labels[ci]+f' · seed {seed}\nOriginal top-5 retained: {frame["metrics"]["5"]["preservation"]:.1%}',fontsize=11)
            ax.set_xticks([]);ax.set_yticks([]);ax.margins(.18)
    handles,names=axes[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=5,fontsize=9)
    fig.suptitle('Matched original-text page maps across five seeds\nCompare local neighborhoods within each panel; coordinates/axes are independent.',fontsize=16)
    fig.tight_layout(rect=(0,.045,1,.965));target=base/'report/seed-gallery.png';fig.savefig(target,dpi=140);plt.close(fig)
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (base/'report/seed-gallery-manifest.json').write_text(json.dumps({'source':str(source),'source_sha256':h(source),'implementation_sha256':h(Path(__file__)),'image_sha256':h(target),'methods':methods,'scope':'Separate scientific figure, not a browser screenshot or coordinate-aligned comparison.'},indent=2)+'\n')
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();print(plot(a.base.resolve()))
