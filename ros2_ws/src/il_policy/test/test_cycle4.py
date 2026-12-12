"""Ciclo 4: ángulo en sin/cos, quitar marcha atrás y validación cruzada por episodios."""

import json
import math

import numpy as np
import pytest
import torch

from il_policy.contract import ContractConfig, build_features
from il_policy.dataset import (DataConfig, ILDataset, augment_with_mirror, clean_dataset,
                               random_mirror_batch, split_cv_fold)
from il_policy.policy import ILPolicy
from il_policy.synthetic import generate_dataset

SC = ContractConfig(goal_encoding='sincos')


def _data(n_episodes=12, seed=0, camera=False, max_steps=120):
    d = generate_dataset(n_episodes=n_episodes, seed=seed, max_steps=max_steps,
                         only_success=False, camera=camera)
    keys = ('scan', 'goal', 'v', 'w', 'episode_id') + (('image',) if camera else ())
    return {k: d[k] for k in keys}


# ------------------------------------------------------------------ sin/cos
def test_sincos_features_and_continuity():
    scan = np.full(90, 3.0)
    x = build_features(scan, [1.0, 0.5], SC)
    assert x.shape == (93,) and SC.input_size == 93 and ContractConfig().input_size == 92
    assert x[-2] == pytest.approx(math.sin(0.5)) and x[-1] == pytest.approx(math.cos(0.5))
    # justo detrás: con ángulo/π salta de +1 a -1; con sin/cos casi no cambia
    a = build_features(scan, [1.0, math.pi - 1e-3], ContractConfig())
    b = build_features(scan, [1.0, -math.pi + 1e-3], ContractConfig())
    assert abs(a[-1] - b[-1]) > 1.9
    a = build_features(scan, [1.0, math.pi - 1e-3], SC)
    b = build_features(scan, [1.0, -math.pi + 1e-3], SC)
    assert np.abs(a - b).max() < 1e-2
    with pytest.raises(ValueError):
        ContractConfig(goal_encoding='polar')


@pytest.mark.parametrize('arch', ['mlp', 'cnn'])
def test_untrained_policy_with_sincos(arch):
    policy = ILPolicy.untrained(SC, arch=arch)
    obs = {'scan': [2.0] * 90, 'goal': [1.0, 3.1]}
    if policy.uses_image:
        obs['image'] = np.full((128, 128, 3), 100, np.uint8)
    v, w = policy.predict(obs)
    assert abs(v) <= SC.v_max and abs(w) <= SC.w_max


def test_random_mirror_with_sincos_matches_offline_mirror():
    data = _data(3, seed=2, camera=True, max_steps=60)
    from il_policy.contract import prepare_images
    data['image'] = prepare_images(data['image'], SC)
    n = len(data['v'])
    ds = ILDataset(data, np.arange(n), SC, use_image=True)
    xf, imgf, yf = random_mirror_batch(ds.x, ds.image, ds.y, p=1.0, goal_encoding='sincos')
    ref = ILDataset(augment_with_mirror(data), np.arange(n, 2 * n), SC, use_image=True)
    torch.testing.assert_close(xf, ref.x)
    torch.testing.assert_close(yf, ref.y)
    assert torch.equal(imgf, ref.image)


# ------------------------------------------------------------- marcha atrás
def test_drop_reverse():
    data = _data(6, seed=3)
    data['v'][:15] = -0.1
    data['success'] = np.full(len(data['v']), -1)
    cfg = ContractConfig()
    clean, rep = clean_dataset(data, cfg, DataConfig(filter_failed=False, drop_idle=False,
                                                     drop_reverse=True))
    assert rep['marcha_atras_eliminadas'] >= 15
    assert (clean['v'] >= -0.02).all()
    _, rep2 = clean_dataset(data, cfg, DataConfig(filter_failed=False, drop_idle=False))
    assert rep2['marcha_atras_eliminadas'] == 0


# ------------------------------------------------------ validación cruzada
def test_cv_folds_cover_every_episode_once():
    ep = np.repeat(np.arange(17), 5)
    seen = []
    for k in range(5):
        tr, va, te = split_cv_fold(ep, 5, k, 0.15, seed=1)
        e_tr, e_va, e_te = (set(np.unique(ep[i])) for i in (tr, va, te))
        assert not (e_tr & e_va) and not (e_tr & e_te) and not (e_va & e_te)
        assert len(e_va) >= 1 and len(tr) + len(va) + len(te) == len(ep)
        seen += sorted(e_te)
    assert sorted(seen) == list(range(17))
    with pytest.raises(ValueError):
        split_cv_fold(np.repeat(np.arange(5), 3), 5, 0, 0.15)


def test_crossval_and_merge(tmp_path):
    from il_policy import crossval
    from il_policy.train import default_config_path, load_config
    path = tmp_path / 'd.npz'
    np.savez_compressed(path, **_data(14, seed=5, max_steps=100))
    base = load_config(default_config_path())
    base['training'].update(epochs=2, patience=2)
    base['data']['filter_failed'] = False   # datos ficticios cortos: muchos "fallidos"
    variants = {'a': base,
                'b': crossval.apply_overrides(base, {'contract.goal_encoding': 'sincos',
                                                     'data.drop_reverse': True})}
    out = tmp_path / 'cv'
    summary = crossval.crossval([path], str(out), variants, folds=3, verbose=False)
    assert [s['variante'] for s in summary] == ['a', 'b']
    assert summary[1]['goal_encoding'] == 'sincos'
    n = summary[0]['n_muestras_test']
    assert n == summary[1]['n_muestras_test'] or summary[1]['drop_reverse']
    folds = (out / 'crossval_folds.csv').read_text().strip().splitlines()
    assert len(folds) == 1 + 2 * 3
    for s in summary:
        assert np.isfinite(s['mae_w_agrupado']) and s['mae_w_std'] >= 0
    assert (out / 'crossval_folds.csv').exists() and (out / 'a' / 'fold_2' / 'best.pt').exists()
    ckpt = ILPolicy.load(str(out / 'b' / 'fold_0' / 'best.pt'))
    assert ckpt.cfg.goal_encoding == 'sincos' and ckpt.model.config['input_size'] == 93
    merged = crossval.merge([str(out), str(out)], str(tmp_path / 'm'), ['x', 'y'])
    assert len(merged) == 4 and merged[2]['variante'] == 'y/a'
    assert json.loads((tmp_path / 'm' / 'crossval_summary.json').read_text())


def test_load_experiments_file():
    from il_policy.crossval import load_experiments
    spec = load_experiments()
    v = spec['variantes']
    assert spec['folds'] == 5 and 'mlp_ciclo3' in v
    assert v['mlp_sincos']['contract']['goal_encoding'] == 'sincos'
    assert v['cnn_sincos_sin_atras']['model']['arch'] == 'cnn'
    assert v['mlp_sincos_sin_atras']['data']['drop_reverse'] is True
