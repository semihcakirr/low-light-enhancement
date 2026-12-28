"""Reproducible pooled LOL-v1 benchmark for fixed classical settings (500 pairs)."""
from pathlib import Path
import argparse, csv, json, os, concurrent.futures, collections
import cv2
import numpy as np
import skimage
from enhance import paired_images, read_image, enhance, metrics, params_checked, METHODS

def evaluate_one(item):
    cv2.setNumThreads(1)
    split, stem, low, high, params = item
    f=read_image(low); ref=read_image(high)
    assert f.shape == ref.shape, (split,stem)
    return [{'split':split,'image':stem,'method':name,**metrics(ref,out)} for name,out in enhance(f,params).items()]

def run(root, out, workers=6):
    p=params_checked()
    items=[]
    for split,expected in [('our485',485),('eval15',15)]:
        pairs=paired_images(root,split)
        if len(pairs)!=expected: raise ValueError(f'{split}: expected {expected}, got {len(pairs)}')
        items.extend((split,stem,low,high,p) for stem,low,high in pairs)
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(evaluate_one,items,chunksize=4),1):
            rows.extend(result)
            if i%25==0 or i==500: print(f'{i}/500 pairs complete',flush=True)
    assert len(rows)==3000
    summary=[]
    for method in METHODS:
        values=[r for r in rows if r['method']==method]
        assert len(values)==500 and len(set((r['split'],r['image']) for r in values))==500
        summary.append({'method':method,'pairs':len(values),'mean_psnr':float(np.mean([r['psnr'] for r in values])),'mean_ssim':float(np.mean([r['ssim'] for r in values])),'std_ssim':float(np.std([r['ssim'] for r in values]))})
    for fname,values in [('per_image.csv',rows),('summary.csv',summary)]:
        with (output/fname).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=values[0].keys());w.writeheader();w.writerows(values)
    (output/'configuration.json').write_text(json.dumps({'dataset':'LOL-v1','scope':'our485 + eval15 (500 matched pairs)','parameters':p,'metric_space':'RGB uint8; arithmetic mean of individual pair PSNR and SSIM','hybrid_caveat':'Alpha was selected and evaluated on the same 500 pairs; the results are descriptive, not an independent holdout.','versions':{'opencv':cv2.__version__,'numpy':np.__version__,'scikit_image':skimage.__version__}},indent=2))
    for r in summary: print(r,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',required=True);parser.add_argument('--out',default='results/full500');parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args();run(a.data,a.out,a.workers)
