"""Ciclo 3: escenarios combinados, obstáculos, tramos sin evaluar, MAE en
sombra, Gazebo (peticiones) y tabla comparativa."""

import csv
import json
import math
import os

import pytest

from il_control import episodes as E
from il_control import gz_tools as G
from il_control import report as R
from il_control.episodes import EpisodeTracker, Obstacle, summarize

HERE = os.path.dirname(__file__)
PKG = os.path.join(HERE, '..')
OWN = os.path.join(PKG, 'config', 'scenarios.yaml')
NAVIL = os.path.join(PKG, '..', 'navil_expert', 'config', 'scenarios.yaml')


def test_own_scenarios_have_obstacles_and_unseen_route():
    sc = E.load_scenario_specs([OWN])
    obs = sc['obstaculos'].obstacles
    assert len(obs) == 2 and {o.shape for o in obs} == {'cilindro', 'caja'}
    assert len(sc['no_visto'].waypoints) == 3 and not sc['no_visto'].obstacles


@pytest.mark.skipif(not os.path.exists(NAVIL), reason='navil_expert no está en el workspace')
def test_combined_with_navil_expert():
    sc = E.load_scenario_specs([NAVIL, OWN])
    for name in ('pasillo_giro', 'ruta_validada', 'obstaculos', 'no_visto', 'mock_circuito'):
        assert name in sc
    # obstaculos recorre la misma ruta que pasillo_giro
    assert [w[:2] for w in sc['obstaculos'].waypoints] == \
        [w[:2] for w in sc['pasillo_giro'].waypoints]


def test_bad_obstacle_type(tmp_path):
    f = tmp_path / 's.yaml'
    f.write_text('escenarios:\n  a:\n    waypoints: [{x: 0, y: 0}]\n'
                 '    obstaculos: [{x: 1, y: 1, tipo: piramide}]\n')
    with pytest.raises(ValueError):
        E.load_scenario_specs([str(f)])


def _res(tr, outcome='success', evaluated=True):
    return tr.result(outcome, evaluated=evaluated, episode_id='x', run_id='r', scenario='s',
                     controller='expert', policy='nav2', repetition=1, waypoint_index=1,
                     waypoint_total=1)


def test_shadow_errors_and_weighted_summary():
    a = EpisodeTracker((1.0, 0.0), 0.0, (0.0, 0.0))
    for _ in range(3):
        a.add_shadow(0.3, 0.0, 0.2, 0.5)        # error v 0.1, w 0.5
    b = EpisodeTracker((1.0, 0.0), 0.0, (0.0, 0.0))
    b.add_shadow(0.2, 0.1, 0.2, 0.1)            # sin error
    b.add_shadow(math.nan, 0, 0, 0)            # se descarta
    ra, rb = _res(a), _res(b)
    assert ra.shadow_samples == 3 and ra.shadow_mae_v == pytest.approx(0.1)
    assert ra.shadow_rmse_w == pytest.approx(0.5)
    s = summarize([ra, rb])
    assert s['shadow_samples'] == 4
    assert s['shadow_mae_w'] == pytest.approx(0.375)   # (3*0.5 + 1*0) / 4
    assert s['shadow_rmse_w'] == pytest.approx(math.sqrt(0.75 * 0.25), abs=1e-3)


def test_unevaluated_legs_excluded_from_summary():
    t = EpisodeTracker((1.0, 0.0), 0.0, (0.0, 0.0))
    s = summarize([_res(t, 'timeout', evaluated=False), _res(t, 'success')])
    assert s['episodes'] == 1 and s['success_rate'] == 1.0


def test_map_to_world_and_requests():
    assert G.map_to_world((1.0, 0.0, 10.0), (2.0, 3.0, 90.0)) == pytest.approx((2.0, 4.0, 100.0))
    req = G.set_pose_request('turtlebot4', (1.0, 2.0, 180.0))
    assert 'name: "turtlebot4"' in req and 'x: 1.0000' in req and 'w: 0.000000' in req
    o = Obstacle(-11.79, -8.5, 'cilindro', 0.25, 0.5)
    cr = G.create_request(o, 'navil_obst_1')
    assert '<radius>0.250</radius>' in cr and 'z: 0.2500' in cr and '\\"' in cr
    assert '<size>0.500 0.500 0.500</size>' in G.obstacle_sdf(Obstacle(0, 0, 'caja'), 'b')
    assert G.remove_request('n') == 'name: "n", type: MODEL'
    assert G.obstacle_names('obstaculos', 2) == ['navil_obstaculos_obst_1',
                                                 'navil_obstaculos_obst_2']
    with pytest.raises(ValueError):
        G.parse_pose('1,2')


def test_gz_service_without_gazebo_fails_gracefully(monkeypatch):
    monkeypatch.setenv('PATH', '/nonexistent')
    ok, out = G.gz_service('warehouse', 'set_pose', 'gz.msgs.Pose', 'name: "x"')
    assert not ok and out


def test_wilson_interval():
    lo, hi = R.wilson(5, 5)
    assert hi == 1.0 and 0.5 < lo < 0.6
    lo, hi = R.wilson(0, 10)
    assert lo == 0.0 and hi < 0.35
    assert all(math.isnan(v) for v in R.wilson(0, 0))


def _write_run(root, name, scenario, policy, outcomes, shadow=False):
    d = root / name
    d.mkdir(parents=True)
    w = E.ResultsWriter(str(d), {'controller': 'policy'})
    for k, oc in enumerate(outcomes):
        t = EpisodeTracker((5.0, 0.0), 0.0, (0.0, 0.0))
        for i in range(51):
            t.update_odom(i * 0.1, 0.0)
        t.update_map(20.0 + k, 5.0 if oc == 'success' else 2.0, 0.0)
        t.add_latency(1.0)
        t.add_scan_min(0.5 + k)
        if oc == 'collision':
            t.add_collision()
        if shadow:
            t.add_shadow(0.3, 0.2, 0.25, 0.1)
        w.add(t.result(oc, evaluated=True, episode_id=str(k), run_id='r', scenario=scenario,
                       controller='expert' if policy == 'nav2' else 'policy', policy=policy,
                       repetition=k + 1, waypoint_index=1, waypoint_total=1))
    # un tramo de aproximación que no debe contar
    t = EpisodeTracker((5.0, 0.0), 0.0, (0.0, 0.0))
    w.add(t.result('timeout', evaluated=False, episode_id='w', run_id='r', scenario=scenario,
                   controller='policy', policy=policy, repetition=1, waypoint_index=0,
                   waypoint_total=1))


def test_report_end_to_end(tmp_path):
    _write_run(tmp_path, 'a', 'pasillo_giro', 'nav2', ['success'] * 3, shadow=True)
    _write_run(tmp_path, 'b', 'pasillo_giro', 'mlp_lidar', ['success', 'collision', 'stuck'])
    _write_run(tmp_path, 'c', 'obstaculos', 'mlp_lidar', ['timeout'])
    R.main([str(tmp_path), '--out', str(tmp_path / 'out')])
    table = json.loads((tmp_path / 'out' / 'comparativa_bucle_cerrado.json').read_text())
    by = {(r['escenario'], r['controlador']): r for r in table}
    nav2, mlp = by[('pasillo_giro', 'nav2')], by[('pasillo_giro', 'mlp_lidar')]
    assert nav2['tramos'] == 3 and nav2['tasa_exito'] == 1.0
    assert nav2['sombra_mae_v'] == pytest.approx(0.05)
    assert nav2['sombra_mae_w'] == pytest.approx(0.1)
    assert mlp['tramos'] == 3 and mlp['exitos'] == 1 and mlp['colisiones'] == 1
    assert mlp['resultados'] == {'success': 1, 'collision': 1, 'stuck': 1}
    assert by[('obstaculos', 'mlp_lidar')]['tiempo_s_media'] is None
    # Nav2 va primero dentro de cada escenario
    assert [r['controlador'] for r in table if r['escenario'] == 'pasillo_giro'] == \
        ['nav2', 'mlp_lidar']
    md = (tmp_path / 'out' / 'comparativa_bucle_cerrado.md').read_text()
    assert '| pasillo_giro | nav2 | 3 | 100 %' in md
    rows = list(csv.DictReader((tmp_path / 'out' / 'comparativa_bucle_cerrado.csv').open()))
    assert len(rows) == 3


def test_report_no_data(tmp_path):
    with pytest.raises(SystemExit):
        R.main([str(tmp_path)])
