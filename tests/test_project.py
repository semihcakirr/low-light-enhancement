import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from enhance import enhance, metrics, paired_images, params_checked, write_image, METHODS, blend_gamma_he
from app import process, encode


def test_gamma_and_original():
    f=np.full((12,12,3),64,dtype=np.uint8)
    out=enhance(f,{'gamma':.5})
    assert list(out)==list(METHODS)
    assert np.array_equal(out['Original'],f)
    assert out['Gamma Correction'][0,0,0]==128
    assert all(v.shape==f.shape and v.dtype==np.uint8 for v in out.values())


def test_black_constant_retinex():
    f=np.zeros((12,12,3),np.uint8)
    assert np.all(enhance(f)['Retinex']==0)


def test_identity_metrics():
    f=np.full((9,9,3),20,np.uint8)
    result=metrics(f,f)
    assert np.isinf(result['psnr']) and result['ssim']==pytest.approx(1)


def test_known_psnr():
    a=np.zeros((9,9,3),np.uint8); b=np.full_like(a,255)
    assert metrics(a,b)['psnr']==pytest.approx(0)


def test_invalid_params():
    for p in [{'gamma':0},{'tiles':3.5},{'sigma':-1},{'alpha':1.1}]:
        with pytest.raises(ValueError): params_checked(p)


def test_pairs(tmp_path):
    f=np.zeros((10,10,3),np.uint8)
    write_image(tmp_path/'eval15/low/1.png',f); write_image(tmp_path/'eval15/high/1.png',f)
    assert len(paired_images(tmp_path))==1
    write_image(tmp_path/'eval15/low/2.png',f)
    with pytest.raises(ValueError): paired_images(tmp_path)


def test_demo_api():
    r=process({'pair':'demo/synthetic_astronaut'})
    assert len(r['results'])==len(METHODS) and r['reference'].startswith('data:image/png')
    assert all(0<=m['metrics']['ssim']<=1 for m in r['results'])


def test_upload_optional_reference():
    f=np.full((12,12,3),55,np.uint8)
    r=process({'low':encode(f)})
    assert r['reference'] is None and all(m['metrics'] is None for m in r['results'])
    with pytest.raises(ValueError): process({'low':encode(f),'high':encode(f[:9])})


def test_dataset_archive_security(tmp_path):
    from download_dataset import extract
    import zipfile
    p=tmp_path/'bad.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('../outside.txt','bad')
    with pytest.raises(ValueError, match='Unsafe'):
        extract(p,tmp_path/'data')
    assert not (tmp_path/'outside.txt').exists()


def test_dataset_validation_rejects_wrong_dimensions(tmp_path):
    from download_dataset import validate
    f=np.zeros((10,10,3),np.uint8)
    for i in range(15):
        write_image(tmp_path/f'eval15/low/{i}.png',f)
        write_image(tmp_path/f'eval15/high/{i}.png',f)
    with pytest.raises(ValueError, match='400×600'):
        validate(tmp_path, test_only=True)


def test_hybrid_exact_and_endpoints():
    f=np.random.default_rng(42).integers(0,256,(12,12,3),dtype=np.uint8)
    out=enhance(f)
    g,h=out['Gamma Correction'],out['Histogram Equalization']
    expected=np.rint((g.astype(np.float32)+h.astype(np.float32))/2).astype(np.uint8)
    assert np.array_equal(out[METHODS[-1]],expected)
    assert np.array_equal(blend_gamma_he(g,h,1),g)
    assert np.array_equal(blend_gamma_he(g,h,0),h)
    assert np.array_equal(enhance(f,{'alpha':1})[METHODS[-1]],g)
    assert np.array_equal(enhance(f,{'alpha':0})[METHODS[-1]],h)
