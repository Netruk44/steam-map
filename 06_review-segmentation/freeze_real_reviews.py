#!/usr/bin/env python3
"""Freeze 30 complete real reviews before running any new segmentation inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-only/extraction/generation-sources.json'
TARGETS={(526870,153423546):'Previously observed Unicode-heavy source',
    (1644940,150560089):'Previously observed long mixed assessment with BBCode',
    (427520,186258911):'Praise and price/DLC complaint; prior smoke reference',
    (3240220,189414007):'Longer account-migration complaint from provisional pair checklist',
    (1472660,191609224):'Literal short criticism',
    (1472660,202089944):'Literal short approval'}


def features(text):
    words=re.findall(r'\w+',text.lower());counts=Counter(words)
    return {'characters':len(text),'whitespace_words':len(text.split()),
        'combining_character_fraction':sum(bool(unicodedata.combining(c)) for c in text)/max(1,len(text)),
        'bbcode':bool(re.search(r'\[/?(?:b|i|u|h[1-6]|list|url|quote|spoiler)\b',text,re.I)),
        'multiple_paragraphs':bool(re.search(r'\n\s*\n',text)),
        'literal_contrast_terms':sorted(set(re.findall(r'\b(?:but|although|however|though|yet)\b',text,re.I))),
        'most_repeated_word':counts.most_common(1)[0] if counts else None}


def freeze(output,seed=42):
    raw=SOURCE.read_bytes();snapshot=json.loads(raw);cases=[];used=set()
    def add(appid,review,reason,role):
        key=(appid,review['review_id'])
        if key in used:raise ValueError('Duplicate source selected')
        used.add(key);text=review['text'] or ''
        cases.append({'id':f'{appid}-{review["review_id"]}','appid':appid,'review_id':review['review_id'],
            'title':snapshot['games'][str(appid)]['variables']['app_name'],'text':text,'was_null':review['text'] is None,
            'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_text_tokens':review['text_token_count'],
            'selection_role':role,'selection_reason':reason,'flags':features(text)})
    for (appid,rid),reason in TARGETS.items():
        review=next(r for r in snapshot['games'][str(appid)]['reviews'] if r['review_id']==rid)
        add(appid,review,reason,'targeted')
    for appid in sorted(map(int,snapshot['games'])):
        remaining=sorted([r for r in snapshot['games'][str(appid)]['reviews'] if (appid,r['review_id']) not in used],key=lambda r:r['review_id'])
        for role in ('seeded_random','seeded_long'):
            pool=[r for r in remaining if (appid,r['review_id']) not in used and (role!='seeded_long' or r['text_token_count']>=300)]
            if not pool:raise ValueError('A frozen stratum has no remaining sources')
            derived=int.from_bytes(hashlib.sha256(f'{seed}:{appid}:{role}'.encode()).digest(),'big')
            selected=random.Random(derived).choice(pool)
            add(appid,selected,'Uniform source draw excluding prior selections' if role=='seeded_random' else 'Uniform draw from sources with at least 300 saved Qwen content tokens',role)
    cases.sort(key=lambda c:(c['appid'],c['review_id']))
    if len(cases)!=30:raise ValueError('Expected 30 distinct original reviews')
    record={'format_version':1,'kind':'frozen_real_segmentation_panel','seed':seed,
        'source_snapshot':str(SOURCE),'source_snapshot_sha256':hashlib.sha256(raw).hexdigest(),'recipe_id':snapshot['recipe']['recipe_id'],
        'selection':'Six declared targeted sources plus one seeded uniform and one seeded long source per game, excluding duplicates before each draw',
        'scope':'Complete original sources; diagnostic flags are text features, not semantic annotations or cleaning rules',
        'counts':{'games':len(snapshot['games']),'reviews':len(cases),'targeted':6,'seeded_random':12,'seeded_long':12},'cases':cases}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:json.dump(record,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps(record['counts']),output)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();freeze(args.output,args.seed)
