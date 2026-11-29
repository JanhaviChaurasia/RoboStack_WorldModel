"""Offline, fixed camera/actuator calibration; never imported by the agent."""
from pathlib import Path
import copy,json
import numpy as np
from cube_pick.varied_boxes import VariedBoxEnv
CALIBRATION_SEEDS=(58434,56235)
SCENES=()
STRIDE=5
def read_calibration():
    assert not set(CALIBRATION_SEEDS) & set(SCENES)
    samples = []
    for seed in CALIBRATION_SEEDS:
        env = VariedBoxEnv(seed=seed, resolution=128, time_limit=180.0)
        try:
            samples.append({'config': copy.deepcopy(env.config), 'action_scale': np.asarray(env.action_scale).copy(), 'low': np.asarray(env.low).copy(), 'high': np.asarray(env.high).copy(), 'joint_names': list(env.joint_names), 'qids': np.asarray(env.qids).copy(), 'rotation': np.asarray(env.rotation).copy(), 'initial_targets': np.asarray(env.targets, dtype=np.float64).copy(), 'qpos_dimension': len(env.data.qpos)})
        finally:
            env.close()
    a, b = samples
    for key in ('action_scale', 'low', 'high', 'qids', 'rotation'):
        assert np.array_equal(a[key], b[key]), ('Nonconstant calibration', key)
    assert np.array_equal(a['initial_targets'][2:], b['initial_targets'][2:]), 'Unexpected vertical or finger reset variation'
    a['initial_xy_samples'] = np.stack([a['initial_targets'][:2], b['initial_targets'][:2]])
    print('[VARIABLE INITIAL XY]', a['initial_xy_samples'])
    print('[PASS] Vertical and finger targets invariant')
    assert a['joint_names'] == b['joint_names']
    assert a['qpos_dimension'] == b['qpos_dimension']
    for key in ('goal_x', 'goal_y', 'goal_half_width'):
        assert getattr(a['config'], key) == getattr(b['config'], key), ('Scene-dependent goal', key)
    materials = sorted({spec.material for sample in samples for spec in sample['config'].objects})
    heights = sorted({float(spec.size[2]) for sample in samples for spec in sample['config'].objects})
    a['materials'] = materials
    a['height_catalog'] = np.asarray(heights)
    print('[FIXED RESET Z AND FINGERS]', a['initial_targets'][2:])
    print('[PUBLIC MATERIAL CATALOG]', materials)
    print('[PUBLIC HEIGHT CATALOG]', heights)
    print('[FIXED GOAL]', a['config'].goal_x, a['config'].goal_y, a['config'].goal_half_width)
    print('[PASS] Fixed calibration agrees across both seeds')
    return a

def command_update(q, block):
    q=np.asarray(q,dtype=np.float64).copy()
    for a in block:
        q=np.clip(q+CAL['action_scale']*np.clip(a,-1,1),CAL['low'],CAL['high'])
    return q

def make_homing_sequence():
    low = CAL['low']
    high = CAL['high']
    scale = CAL['action_scale']
    assert np.all(scale > 0)
    assert np.all(high > low)
    assert CAL['joint_names'][:3] == ['wrist_x', 'wrist_y', 'wrist_z']
    q = CAL['initial_targets'].copy()
    q[:2] = high[:2]
    commands = []

    def append_action(a):
        nonlocal q
        a = np.asarray(a, dtype=np.float32)
        assert a.shape == (25,)
        assert np.isfinite(a).all()
        assert np.max(np.abs(a)) <= 1.00001
        commands.append(a.copy())
        q = np.clip(q + scale * a, low, high)

    def pad_to_boundary():
        while len(commands) % STRIDE:
            append_action(np.zeros(25, dtype=np.float32))

    def move_to(desired, indices):
        desired = np.asarray(desired, dtype=np.float64)
        indices = np.asarray(indices, dtype=int)
        assert np.all(desired >= low[indices])
        assert np.all(desired <= high[indices])
        for _ in range(100):
            delta = desired - q[indices]
            if np.max(np.abs(delta)) < 1e-08:
                break
            a = np.zeros(25, dtype=np.float32)
            a[indices] = np.clip(delta / scale[indices], -1.0, 1.0)
            append_action(a)
        else:
            raise RuntimeError('Homing motion did not converge')
        pad_to_boundary()
    clearance = 0.65
    move_to([clearance], [2])
    raise_end = len(commands)
    assert abs(q[2] - clearance) < 1e-07
    saturation_ticks = int(np.ceil(np.max((high[:2] - low[:2]) / scale[:2]))) + 1
    saturation_ticks = STRIDE * int(np.ceil(saturation_ticks / STRIDE))
    for _ in range(saturation_ticks):
        a = np.zeros(25, dtype=np.float32)
        a[:2] = -1.0
        append_action(a)
    assert np.array_equal(q[:2], low[:2])
    saturation_end = len(commands)
    home_xy = CAL['initial_xy_samples'].mean(axis=0)
    move_to(home_xy, [0, 1])
    horizontal_end = len(commands)
    move_to([CAL['initial_targets'][2]], [2])
    for _ in range(STRIDE):
        append_action(np.zeros(25, dtype=np.float32))
    commands = np.stack(commands)
    assert len(commands) % STRIDE == 0
    blocks = commands.reshape(-1, STRIDE, 25)
    final_q = q.copy()
    for x in (low[0], high[0]):
        for y in (low[1], high[1]):
            start = CAL['initial_targets'].copy()
            start[:2] = [x, y]
            reconstructed = start
            for block in blocks:
                reconstructed = command_update(reconstructed, block)
            error = float(np.max(np.abs(reconstructed - final_q)))
            assert error < 1e-07, ('Synchronization failed', x, y, error)
    assert np.all(commands[:, 3:] == 0)
    print('[PASS] Homing converges from all XY limit corners')
    print('[HOMING PHASES]', {'raise_end': raise_end, 'saturation_end': saturation_end, 'horizontal_end': horizontal_end, 'total_steps': len(commands)})
    print('[HOMING TIME S]', 0.1 * len(commands))
    print('[KNOWN FINAL TARGETS]', final_q)
    return (blocks, final_q)

def main():
    global CAL
    CAL=read_calibration()
    blocks,final=make_homing_sequence()
    assert blocks.shape==(32,5,25)
    cameras=[]
    for seed in CALIBRATION_SEEDS:
        env=VariedBoxEnv(seed=seed,resolution=128,time_limit=180.)
        try:
            data={}
            for name in ('front','side'):
                i=env.model.camera(name).id
                data[name]=dict(position=env.data.cam_xpos[i].tolist(),rotation=env.data.cam_xmat[i].reshape(3,3).tolist(),fovy=float(env.model.cam_fovy[i]))
            cameras.append(data)
        finally: env.close()
    assert cameras[0]==cameras[1], 'Camera calibration not invariant'
    d={k:np.asarray(CAL[k]).tolist() for k in ('action_scale','low','high','rotation','initial_targets','initial_xy_samples','height_catalog','qids')}
    d.update({k:CAL[k] for k in ('joint_names','qpos_dimension','materials')})
    d.update({k:float(getattr(CAL['config'],k)) for k in ('goal_x','goal_y','goal_half_width')})
    # No scene object identities, poses, images, or simulator handles are exported.
    d.update(cameras=cameras[0],home_blocks=blocks.tolist(),home_final=final.tolist())
    path=Path(__file__).with_name('structured_calibration.json')
    if path.exists():
        assert json.loads(path.read_text())==d, 'Existing calibration differs'
    else: path.write_text(json.dumps(d,indent=2))
    print('[PASS] Offline fixed calibration exported',path)
if __name__=='__main__': main()
