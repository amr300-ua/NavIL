"""Lectura de los datos de il_data, limpieza, simetría, split, barrido y gráficas."""

import json

from il_data.dataset_io import guardar_npz
from il_data.schema import MuestraNavegacion
import numpy as np
import pytest

from il_policy.contract import ContractConfig, scan_angles, wrap_angle
from il_policy.dataset import (DataConfig, augment_with_mirror, clean_dataset, diagnostics,
                               load_npz, mirror_indices, prepare_splits)
from il_policy.synthetic import generate_dataset
from il_policy.train import DEFAULTS, merge_config

CFG = ContractConfig()


def _write_episode(folder, ep, outcome, n=20, final_dist=0.2, min_scan=3.0, idle_first=0):
    """Escribe un episodio exactamente como navil-bag-to-dataset."""
    dist = np.linspace(3.0, final_dist, n)
    muestras = []
    for k in range(n):
        scan = [3.0] * 90
        scan[10] = min_scan
        moving = k >= idle_first
        muestras.append(MuestraNavegacion(
            marca_temporal=0.05 * k, id_episodio=ep, lecturas_lidar=scan,
            distancia_objetivo=float(dist[k]), angulo_objetivo=0.3,
            velocidad_lineal_experta=0.2 if moving else 0.0,
            velocidad_angular_experta=0.1 if moving else 0.0))
    path = folder / f'episodio_{ep:03d}.npz'
    guardar_npz(muestras, path)
    path.with_suffix('.metadata.json').write_text(json.dumps({'outcome': outcome}))
    return path


@pytest.fixture
def il_data_dir(tmp_path):
    _write_episode(tmp_path, 1, 'success')
    _write_episode(tmp_path, 2, 'failed')                    # Nav2 abortó
    _write_episode(tmp_path, 3, 'unknown', final_dist=2.5)   # no llega
    _write_episode(tmp_path, 4, 'unknown', min_scan=0.05)    # contacto
    _write_episode(tmp_path, 5, 'success', idle_first=4)     # arranque parado
    for ep in range(6, 13):
        _write_episode(tmp_path, ep, 'success')
    return tmp_path


# ------------------------------------------------------------ lectura y limpieza
def test_reads_il_data_files_and_outcome(il_data_dir):
    data = load_npz(il_data_dir, CFG)
    assert len(data['v']) == 12 * 20
    assert len(np.unique(data['episode_id'])) == 12
    assert sorted(np.unique(data['success'])) == [-1, 0, 1]


def test_cleaning_rejects_failed_and_idle(il_data_dir):
    clean, rep = clean_dataset(load_npz(il_data_dir, CFG), CFG, DataConfig())
    assert rep['episodios_descartados'] == 3
    assert rep['motivos'] == {'fallido': 1, 'no_llega': 1, 'colision': 1}
    assert rep['paradas_eliminadas'] == 4
    assert rep['muestras_salida'] == 9 * 20 - 4
    assert len(np.unique(clean['episode_id'])) == 9


def test_cleaning_everything_raises(il_data_dir):
    with pytest.raises(ValueError):
        clean_dataset(load_npz(il_data_dir, CFG), CFG, DataConfig(goal_tol=0.01))


def test_split_is_fixed_before_cleaning(il_data_dir):
    data = load_npz(il_data_dir, CFG)
    on = merge_config(DEFAULTS, {'data': {'filter_failed': True, 'drop_idle': True},
                                 'training': {'val_frac': 0.2, 'test_frac': 0.2}})
    off = merge_config(DEFAULTS, {'training': {'val_frac': 0.2, 'test_frac': 0.2}})
    d_on, (_, _, te_on), _ = prepare_splits(data, CFG, on)
    d_off, (_, _, te_off), _ = prepare_splits(data, CFG, off)
    assert set(d_on['episode_id'][te_on]) <= set(d_off['episode_id'][te_off])


def test_diagnostics_detect_sign_convention_error():
    data = generate_dataset(n_episodes=10, seed=2, max_steps=300)
    data['success'] = np.ones(len(data['v']), np.int8)
    assert diagnostics(data, CFG)['corr_angulo_w'] > 0
    data['w'] = -data['w']
    d = diagnostics(data, CFG)
    assert d['corr_angulo_w'] < 0 and any('signo' in a for a in d['avisos'])


# ---------------------------------------------------------------- simetría
def test_mirror_indices_reflect_angles():
    ang = scan_angles(90)
    idx = mirror_indices(90)
    np.testing.assert_allclose(wrap_angle(ang[idx] + ang), 0.0, atol=1e-9)
    assert idx[0] == 0 and idx[45] == 45 and idx[22] == 68


def test_mirror_flips_turns_and_obstacles():
    data = generate_dataset(n_episodes=4, seed=3, max_steps=200)
    data = {k: data[k] for k in ('scan', 'goal', 'v', 'w', 'episode_id')}
    data['scan'][0, :] = 5.0
    data['scan'][0, 22] = 0.4                        # obstáculo a la izquierda
    aug = augment_with_mirror(data)
    n = len(data['v'])
    np.testing.assert_allclose(aug['w'][n:], -data['w'])
    np.testing.assert_allclose(aug['goal'][n:, 1], -data['goal'][:, 1])
    np.testing.assert_allclose(aug['v'][n:], data['v'])
    assert np.argmin(aug['scan'][n]) == 68           # ... pasa a la derecha
    assert len(np.unique(aug['episode_id'])) == 2 * len(np.unique(data['episode_id']))


# ------------------------------------------- entrenamiento, evaluación, barrido
@pytest.fixture(scope='module')
def nav2_like_dir(tmp_path_factory):
    """Recorridos ficticios guardados como il_data, con fallos y arranques parados."""
    folder = tmp_path_factory.mktemp('nav2_runs')
    data = generate_dataset(n_episodes=60, seed=7, max_steps=300, only_success=False)
    oc = data['episode_outcome']
    for e in np.unique(data['episode_id']):
        m = data['episode_id'] == e
        idle = np.zeros(m.sum(), bool)
        idle[:6] = True
        muestras = [MuestraNavegacion(
            marca_temporal=0.1 * k, id_episodio=int(e),
            lecturas_lidar=[float(x) for x in data['scan'][m][k]],
            distancia_objetivo=float(data['goal'][m][k, 0]),
            angulo_objetivo=float(data['goal'][m][k, 1]),
            velocidad_lineal_experta=0.0 if idle[k] else float(data['v'][m][k]),
            velocidad_angular_experta=0.0 if idle[k] else float(data['w'][m][k]))
            for k in range(m.sum())]
        path = folder / f'episodio_{int(e):03d}.npz'
        guardar_npz(muestras, path)
        outcome = 'success' if oc[e] == 'success' else 'failed'
        path.with_suffix('.metadata.json').write_text(json.dumps({'outcome': outcome}))
    return folder


def test_train_and_evaluate_on_il_data_files(nav2_like_dir, tmp_path):
    from il_policy import evaluate
    from il_policy.policy import ILPolicy
    from il_policy.train import default_config_path, load_config, train

    cfg = load_config(default_config_path())  # limpieza y simetría activadas
    cfg['training'].update(epochs=12, patience=12)
    metrics = train([nav2_like_dir], tmp_path / 'm', cfg, verbose=False)
    assert metrics['data']['paradas_eliminadas'] > 0
    assert metrics['test']['mae_w'] < metrics['test']['baseline_mae_w']

    out = tmp_path / 'eval.json'
    evaluate.main(['--model', str(tmp_path / 'm' / 'best.pt'), '--data', str(nav2_like_dir),
                   '--out', str(out)])
    ev = json.loads(out.read_text())
    assert ev['n_samples'] == metrics['test']['n_samples']      # mismo test que en train
    assert ev['mae_w'] == pytest.approx(metrics['test']['mae_w'], rel=1e-5)

    policy = ILPolicy.load(str(tmp_path / 'm' / 'best.pt'))
    _, wl = policy.predict({'scan': [6.0] * 90, 'goal': [2.0, 1.0]})
    _, wr = policy.predict({'scan': [6.0] * 90, 'goal': [2.0, -1.0]})
    assert wl > 0 > wr


def test_sweep_and_plots(nav2_like_dir, tmp_path):
    pytest.importorskip('matplotlib')
    from il_policy.dataset import load_npz as load
    from il_policy.evaluate import make_plots
    from il_policy.policy import ILPolicy
    from il_policy.train import default_config_path, load_config, sweep

    base = load_config(default_config_path())
    base['training']['epochs'] = 3
    rows = sweep([nav2_like_dir], tmp_path / 's', base, {'model.hidden': [[32], [64, 64]]},
                 verbose=False)
    assert len(rows) == 2 and (tmp_path / 's' / 'best.pt').exists()
    policy = ILPolicy.load(str(tmp_path / 's' / 'best.pt'))
    data, (_, _, te), _ = prepare_splits(load(nav2_like_dir, CFG), CFG, base)
    files = make_plots(policy, data, te, str(tmp_path / 'p'), str(tmp_path / 's' / 'history.csv'))
    assert len(files) == 4
