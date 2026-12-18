"""Ciclo 3: contrato v2 (cámara), CNN multimodal, simetría con imagen y comparación."""

import json

from il_data.dataset_io import guardar_npz
from il_data.schema import MuestraNavegacion
import numpy as np
import pytest
import torch

from il_policy.contract import (MULTIMODAL_CONTRACT_VERSION, ContractConfig, mirror_images,
                                prepare_images, validate_dataset)
from il_policy.dataset import (ILDataset, augment_with_mirror, load_npz, mirror_indices,
                               random_mirror_batch)
from il_policy.model import MultimodalPolicy, build_model
from il_policy.policy import ILPolicy
from il_policy.synthetic import generate_dataset

CFG = ContractConfig()


# ------------------------------------------------------------------ contrato
def test_prepare_images_block_mean_and_resize():
    img = np.zeros((128, 128, 3), np.uint8)
    img[:, 64:] = 200
    small = prepare_images(img, CFG)
    assert small.shape == (64, 64, 3) and small.dtype == np.uint8
    assert small[0, 0, 0] == 0 and small[0, -1, 0] == 200
    batch = prepare_images(np.stack([img, img]), CFG)
    assert batch.shape == (2, 64, 64, 3)
    odd = prepare_images(np.zeros((100, 140, 3), np.uint8), CFG)   # bilineal de il_data
    assert odd.shape == (64, 64, 3)
    with pytest.raises(ValueError):
        prepare_images(img.astype(np.float32), CFG)
    with pytest.raises(ValueError):
        prepare_images(np.zeros((64, 64), np.uint8), CFG)


def test_validate_dataset_checks_image():
    n = 4
    ok = {'scan': np.zeros((n, 90)), 'goal': np.zeros((n, 2)), 'v': np.zeros(n),
          'w': np.zeros(n), 'episode_id': np.zeros(n)}
    with pytest.raises(KeyError):
        validate_dataset(ok, CFG, require_image=True)
    assert validate_dataset({**ok, 'image': np.zeros((n, 128, 128, 3), np.uint8)}, CFG) == n
    with pytest.raises(ValueError):
        validate_dataset({**ok, 'image': np.zeros((n, 128, 128, 3), np.float32)}, CFG)


# ------------------------------------------------------------------- modelo
def test_multimodal_shapes_and_bounds():
    m = MultimodalPolicy()
    x = torch.randn(5, 92) * 5
    img = torch.randint(0, 256, (5, 64, 64, 3), dtype=torch.uint8)
    y = m(x, img)
    assert y.shape == (5, 2) and torch.all(y.abs() <= 1)
    with pytest.raises(ValueError):
        m(x)
    m2 = build_model(m.config)
    m2.load_state_dict(m.state_dict())
    assert build_model({'arch': 'cnn', 'use_lidar': False})(x, img).shape == (5, 2)


def test_camera_only_model_ignores_lidar():
    m = build_model({'arch': 'cnn', 'use_lidar': False}).eval()
    img = torch.full((1, 64, 64, 3), 100, dtype=torch.uint8)
    x1, x2 = torch.zeros(1, 92), torch.ones(1, 92)
    x2[:, -2:] = 0
    assert torch.allclose(m(x1, img), m(x2, img))


def test_policy_with_camera_requires_image():
    policy = ILPolicy.untrained(arch='cnn')
    assert policy.uses_image
    obs = {'scan': [2.0] * 90, 'goal': [1.0, 0.2]}
    with pytest.raises(KeyError):
        policy.predict(obs)
    v, w = policy.predict({**obs, 'image': np.full((128, 128, 3), 90, np.uint8)})
    assert abs(v) <= CFG.v_max and abs(w) <= CFG.w_max
    assert not ILPolicy.untrained().uses_image


def test_predict_batch_matches_predict_with_image():
    policy = ILPolicy.untrained(arch='cnn')
    rng = np.random.default_rng(0)
    scan = rng.uniform(0.2, 5, (6, 90)).astype(np.float32)
    goal = np.stack([rng.uniform(0, 5, 6), rng.uniform(-3, 3, 6)], 1).astype(np.float32)
    img = rng.integers(0, 256, (6, 128, 128, 3), dtype=np.uint8)
    vb, wb = policy.predict_batch(scan, goal, img, batch_size=4)
    for i in range(6):
        v, w = policy.predict({'scan': scan[i], 'goal': goal[i], 'image': img[i]})
        assert v == pytest.approx(vb[i], abs=1e-5) and w == pytest.approx(wb[i], abs=1e-5)


# ----------------------------------------------------------------- simetría
def test_mirror_with_image_is_consistent():
    data = generate_dataset(n_episodes=2, seed=4, max_steps=60, camera=True, only_success=False)
    data = {k: data[k] for k in ('scan', 'goal', 'v', 'w', 'episode_id', 'image')}
    aug = augment_with_mirror(data)
    n = len(data['v'])
    np.testing.assert_array_equal(aug['image'][n:], data['image'][:, :, ::-1])
    np.testing.assert_array_equal(mirror_images(mirror_images(data['image'])), data['image'])


def test_random_mirror_batch_matches_offline_mirror():
    data = generate_dataset(n_episodes=2, seed=5, max_steps=60, camera=True, only_success=False)
    data = {k: data[k] for k in ('scan', 'goal', 'v', 'w', 'episode_id', 'image')}
    ds = ILDataset(data, np.arange(len(data['v'])), CFG, use_image=True)
    x, img, y = ds.x, ds.image, ds.y
    xf, imgf, yf = random_mirror_batch(x, img, y, p=1.0)       # todo reflejado
    aug = augment_with_mirror({**data, 'image': prepare_images(data['image'], CFG)})
    n = len(data['v'])
    ref = ILDataset(aug, np.arange(n, 2 * n), CFG, use_image=True)
    torch.testing.assert_close(xf, ref.x)
    torch.testing.assert_close(yf, ref.y)
    assert torch.equal(imgf, ref.image)
    assert torch.equal(x[:, :90][:, torch.from_numpy(mirror_indices(90))], xf[:, :90])
    same = random_mirror_batch(x, img, y, p=0.0)
    assert same[0] is x


# ----------------------------------------------------- datos v2 de il_data
def _write_v2(folder, data, with_image=True):
    for e in np.unique(data['episode_id']):
        m = np.flatnonzero(data['episode_id'] == e)
        muestras = [MuestraNavegacion(
            marca_temporal=0.05 * k, id_episodio=int(e),
            lecturas_lidar=[float(s) for s in data['scan'][i]],
            distancia_objetivo=float(data['goal'][i, 0]),
            angulo_objetivo=float(data['goal'][i, 1]),
            velocidad_lineal_experta=float(data['v'][i]),
            velocidad_angular_experta=float(data['w'][i]),
            imagen_rgb=data['image'][i] if with_image else None)
            for k, i in enumerate(m)]
        path = folder / f'episodio_{int(e):03d}.npz'
        guardar_npz(muestras, path)
        path.with_suffix('.metadata.json').write_text(json.dumps({'outcome': 'success'}))


@pytest.fixture(scope='module')
def v2_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp('nav2_runs_v2')
    _write_v2(folder, generate_dataset(n_episodes=24, seed=11, max_steps=150, camera=True,
                                       only_success=False))
    return folder


def test_load_v2_and_mixing_is_rejected(v2_dir, tmp_path):
    data = load_npz(v2_dir, CFG)
    assert data['image'].shape[1:] == (64, 64, 3)
    assert 'image' not in load_npz(v2_dir, CFG, load_images=False)
    v1 = tmp_path / 'v1'
    v1.mkdir()
    _write_v2(v1, generate_dataset(n_episodes=2, seed=1, max_steps=40, only_success=False),
              with_image=False)
    with pytest.raises(KeyError):
        load_npz(v1, CFG, load_images=True)
    for f in list(v1.glob('*')):
        (v2_dir / f'z_{f.name}').write_bytes(f.read_bytes())
    try:
        with pytest.raises(ValueError):
            load_npz(v2_dir, CFG)
    finally:
        for f in v2_dir.glob('z_*'):
            f.unlink()


def test_train_cnn_evaluate_and_compare(v2_dir, tmp_path):
    from il_policy import evaluate
    from il_policy.train import default_config_path, load_config, train

    cnn = load_config(default_config_path('policy_cnn.yaml'))
    cnn['contract']['image_size'] = 32
    cnn['model'].update(channels=[16, 32, 32], image_emb=32, lidar_hidden=[64],
                        head_hidden=[64])
    cnn['training'].update(epochs=4, patience=4, batch_size=128, lr=2e-3)
    m = train([v2_dir], tmp_path / 'cnn', cnn, verbose=False)
    ckpt = torch.load(tmp_path / 'cnn' / 'best.pt', weights_only=False)
    assert ckpt['contract_version'] == MULTIMODAL_CONTRACT_VERSION
    assert np.isfinite(m['test']['mae_w'])

    out = tmp_path / 'eval.json'
    evaluate.main(['--model', str(tmp_path / 'cnn' / 'best.pt'), '--data', str(v2_dir),
                   '--out', str(out)])
    ev = json.loads(out.read_text())
    assert ev['mae_w'] == pytest.approx(m['test']['mae_w'], rel=1e-4)

    mlp = load_config(default_config_path())
    mlp['training'].update(epochs=3, patience=3)
    train([v2_dir], tmp_path / 'mlp', mlp, verbose=False)       # ignora la imagen
    rows = evaluate.compare_models([tmp_path / 'mlp' / 'best.pt', tmp_path / 'cnn' / 'best.pt'],
                                   [v2_dir], out_dir=str(tmp_path / 'cmp'), verbose=False)
    assert [r['camara'] for r in rows] == [False, True]
    assert rows[1]['mae_w_sin_imagen'] is not None
    data = json.loads((tmp_path / 'cmp' / 'comparativa.json').read_text())
    assert data['mismos_episodios']


def test_old_mlp_checkpoint_still_loads(tmp_path):
    """Los checkpoints v1 (ciclos 1-2) siguen funcionando en il_control."""
    from il_policy.train import DEFAULTS, train
    path = tmp_path / 'd.npz'
    np.savez_compressed(path, **generate_dataset(n_episodes=12, seed=0, max_steps=100,
                                                 only_success=False))
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['training'].update(epochs=2)
    train([path], tmp_path / 'm', cfg, verbose=False)
    ckpt = torch.load(tmp_path / 'm' / 'best.pt', weights_only=False)
    assert ckpt['contract_version'] == '1.0'
    policy = ILPolicy.load(str(tmp_path / 'm' / 'best.pt'))
    assert not policy.uses_image
    policy.predict({'scan': [3.0] * 90, 'goal': [1.0, 0.0]})
