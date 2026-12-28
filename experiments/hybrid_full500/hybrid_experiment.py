"""Exploratory classical gamma/HE image fusion, selected on all 500 pairs.
Usage: python hybrid_experiment.py --data PATH_TO_LOL --project PATH_TO_LOWLIGHTLAB --out DIRECTORY
The existing reference images are used exclusively to score outputs.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

# The project's same RGB metric implementation is imported in the entry point.
P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--data', type=Path, required=True)
P.add_argument('--project', type=Path, required=True)
P.add_argument('--out', type=Path, required=True)
P.add_argument('--workers',type=int,default=6)
ARGS=P.parse_args()
sys.path.insert(0,str(ARGS.project.resolve()))
from enhance import read_image, write_image, metrics, paired_images, enhance, DEFAULTS

ALPHAS=(0.0,0.25,0.5,0.75,1.0)
cv2.setNumThreads(1)

def components(f):
    hsv=cv2.cvtColor(f,cv2.COLOR_RGB2HSV)
    v=hsv[:,:,2]
    lut=np.rint(255*(np.arange(256)/255.)**DEFAULTS['gamma']).astype(np.uint8)
    cs=[]
    for channel in (cv2.LUT(v,lut),cv2.equalizeHist(v)):
        rgb=hsv.copy();rgb[:,:,2]=channel
        cs.append(cv2.cvtColor(rgb,cv2.COLOR_HSV2RGB))
    return cs

def blend(gamma,he,alpha):
    return np.rint(alpha*gamma.astype(np.float32)+(1-alpha)*he.astype(np.float32)).clip(0,255).astype(np.uint8)

def full_pair(pair):
    split,name,lo,hi=pair
    f,ref=read_image(lo),read_image(hi)
    if f.shape!=ref.shape:raise ValueError(name)
    gamma,he=components(f)
    return [{'split':split,'image':name,'alpha':a,**metrics(ref,blend(gamma,he,a))} for a in ALPHAS]

def writecsv(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    out=ARGS.out.resolve();out.mkdir(parents=True,exist_ok=True)
    splits = {split: paired_images(ARGS.data, split) for split in ('our485', 'eval15')}
    assert len(splits['our485']) == 485 and len(splits['eval15']) == 15
    pairs = [(split,*pair) for split, group in splits.items() for pair in group]
    sample=read_image(pairs[0][2]);full=enhance(sample)
    g,h=components(sample)
    assert np.array_equal(g,full['Gamma Correction']) and np.array_equal(h,full['Histogram Equalization'])
    print('Component output equality verified. Starting all 500 pairs.',flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=ARGS.workers) as pool:
        for i,data in enumerate(pool.map(full_pair,pairs,chunksize=3),1):
            rows.extend(data)
            if i%25==0 or i==500:print(f'Full sweep {i}/500',flush=True)
    assert len(rows)==2500 and len({(r['split'],r['image'],r['alpha']) for r in rows})==2500
    writecsv(out/'full500_per_image.csv',rows)
    summary=[]
    for a in ALPHAS:
        rs=[r for r in rows if r['alpha']==a]
        summary.append({'alpha':a,'gamma_percent':int(a*100),'he_percent':100-int(a*100),'pairs':len(rs),'mean_psnr':float(np.mean([r['psnr'] for r in rs])),'mean_ssim':float(np.mean([r['ssim'] for r in rs]))})
    # Selection rule fixed BEFORE evaluation: min-max scale each metric across
    # the five candidates, average the scaled scores equally.
    for key in ('mean_psnr','mean_ssim'):
        lo=min(x[key] for x in summary);hi=max(x[key] for x in summary)
        for x in summary:x[key+'_normalized']=(x[key]-lo)/(hi-lo) if hi>lo else 1.
    for x in summary:x['selection_score']=(x['mean_psnr_normalized']+x['mean_ssim_normalized'])/2
    selected=max((x for x in summary if 0<x['alpha']<1),key=lambda x:(x['selection_score'],x['mean_ssim']))
    alpha=selected['alpha']
    writecsv(out/'full500_summary.csv',summary)
    (out/'selection.json').write_text(json.dumps({'selected_alpha':alpha,'gamma':DEFAULTS['gamma'],'criterion':'Maximize equal-weight average of min-max normalized mean PSNR and mean SSIM over interior alphas; endpoints included in normalization; ties favor SSIM','candidates':list(ALPHAS),'selection_pairs':len(pairs),'scope':'our485 + eval15','evaluation':'Parameters selected and evaluated on the same 500 pairs; no independent generalization claim.','provenance':'Full rerun directly from the raw paired dataset.','versions':{'numpy':np.__version__,'opencv':cv2.__version__}},indent=2)+'\n')
    print('Selected alpha',alpha,flush=True)
    for row in summary: print(row,flush=True)

if __name__=='__main__':main()
