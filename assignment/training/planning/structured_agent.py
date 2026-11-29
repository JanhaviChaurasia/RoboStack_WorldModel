"""Inference-only consolidation of the frozen early-lift system.
No environment instances, scene seed lookup, dataset or archived score loading.
The controller's legacy privileged() interface is implemented by an array-only
belief snapshot; it never refers to a simulator.
"""
from pathlib import Path
from dataclasses import replace, fields
from types import SimpleNamespace
from collections import deque, Counter
from functools import wraps
import copy, itertools, json, inspect
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage
from cube_pick.mixed_stacking import ObjectSpec, MixedSceneConfig
from assignment.training.data.scripted import ScriptedStackPolicy

ROOT = Path(__file__).resolve().parents[3]
WM = ROOT / 'experiments/task_aligned_planning/final_performance_benchmark/structured_wm'
CAL_PATH = Path(__file__).with_name('structured_calibration.json')
SCALE = POSITION_SCALE = .1
STATE_DIM = 64
CONT_DIM = 36
XYZ = slice(0,12)
BOUNDS = slice(12,36)
EDGES = [(i,j) for i in range(4) for j in range(4) if i != j]
FEATURE_DIM = 65
F_DIM = 164
FUSION = MODE_FUSION = .7
K = 8
STRIDE = 5
MAX_STEPS = 1800  # preserve original controller's park timing, not evaluator horizon
METHODS = ('analytical','contact_hybrid')
DEVICE = torch.device('cpu')
CAMERAS = ('front','side')
CACHE = '_relational_augmentation_measurement_v1'
STATE_ATTR = '_stack_preserving_recovery_state'
MIN_GAP, MAX_GAP, MIN_OVERLAP = -.024,.016,.20
MASK = ~np.eye(4,dtype=bool)
PHASES = ('select','clear','approach','descend','close','lift','transport','lower','release','retreat','settle','failed_grasp','stop','other')
EARLY_TICKS, RISE_THRESHOLD_M = 20,.020
stats, protection_stats = Counter(), Counter()
protection_events = []
Policy = ScriptedStackPolicy

def color_masks(rgb):
    x = rgb.astype(np.float32) / 255.0
    r, g, b = (x[..., 0], x[..., 1], x[..., 2])
    blue = (b > 0.2) & (b > 1.25 * r) & (b > 1.06 * g)
    orange = (r > 0.3) & (r > 1.2 * g) & (g > 1.25 * b)
    purple = (r > 0.18) & (b > 0.22) & (r > 1.2 * g) & (b > 1.2 * g) & (b < 1.9 * r)
    return {'blue': blue, 'orange': orange, 'purple': purple}

def components(mask, min_area=8):
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2), dtype=bool))
    labels, count = ndimage.label(mask)
    found = []
    for idx in range(1, count + 1):
        yy, xx = np.nonzero(labels == idx)
        if len(xx) < min_area:
            continue
        x0, x1 = (int(xx.min()), int(xx.max()))
        y0, y1 = (int(yy.min()), int(yy.max()))
        found.append({'cx': float(xx.mean()), 'cy': float(yy.mean()), 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1, 'area': int(len(xx))})
    return sorted(found, key=lambda d: d['area'], reverse=True)

def triangulate(rays):
    """Least-squares closest point to both 3D rays."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for origin, direction in rays:
        projection = np.eye(3) - np.outer(direction, direction)
        A += projection
        b += projection @ origin
    if np.linalg.cond(A) > 100000000.0:
        raise RuntimeError('Camera rays are poorly conditioned')
    point = np.linalg.solve(A, b)
    distances = []
    for origin, direction in rays:
        offset = point - origin
        depth = float(np.dot(offset, direction))
        if depth <= 0:
            raise RuntimeError('Triangulated point is behind a camera')
        perpendicular = offset - depth * direction
        distances.append(float(np.linalg.norm(perpendicular)))
    return (point, distances)

def camera_ray(calibration, camera_name, pixel):
    c = calibration[camera_name]
    position = np.asarray(c['position'],dtype=float)
    rotation = np.asarray(c['rotation'],dtype=float)
    fovy = float(c['fovy'])
    f = 64. / np.tan(np.deg2rad(fovy)/2)
    u,v = pixel
    direction = rotation @ np.array([(u-63.5)/f,-(v-63.5)/f,-1.])
    direction /= np.linalg.norm(direction)
    return position, direction, fovy
stereo = SimpleNamespace(color_masks=color_masks,components=components,camera_ray=camera_ray,triangulate=triangulate,CAMERAS=CAMERAS)

class VisualBelief:

    def candidates(self, env, masks, color):
        detections = [[d for d in stereo.components(masks[c][color]) if 15 <= d['area'] <= 350] for c in range(2)]
        candidates = []
        for i, left in enumerate(detections[0]):
            for j, right in enumerate(detections[1]):
                try:
                    rays = [stereo.camera_ray(env, stereo.CAMERAS[c], np.asarray([d['cx'], d['cy']], dtype=float))[:2] for c, d in enumerate((left, right))]
                    xyz, errors = stereo.triangulate(rays)
                    xyz = np.asarray(xyz, dtype=float)
                    residual = float(np.max(errors))
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    continue
                if not np.isfinite(xyz).all():
                    continue
                if not 0.005 <= xyz[2] <= 0.65:
                    continue
                if not np.isfinite(residual):
                    continue
                if residual > 0.018:
                    continue
                candidates.append({'left': i, 'right': j, 'xyz': xyz, 'residual': residual})
        return candidates

detector = VisualBelief()

def detect_frame(frame):
    assert frame.shape == (128, 256, 3)
    images = (frame[:, :128], frame[:, 128:])
    masks = [stereo.color_masks(image) for image in images]
    candidates = []
    for color in sorted(masks[0]):
        for candidate in detector.candidates(camera_env, masks, color):
            candidates.append({'xyz': np.asarray(candidate['xyz'], dtype=np.float32), 'color': color, 'left': (color, candidate['left']), 'right': (color, candidate['right']), 'residual': float(candidate['residual'])})
    return candidates

class MeasurementHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.object_encoder = nn.Sequential(nn.Linear(FEATURE_DIM, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU())
        self.object_head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 13))
        self.edge_head = nn.Sequential(nn.Linear(128 * 2 + 3, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        z = self.object_encoder(x)
        raw = self.object_head(z)
        measured_xyz = x[:, :, :3]
        initial_bounds = x[:, :, 6:12]
        visible = x[:, :, 12:13]
        xyz = measured_xyz + 0.15 * torch.tanh(raw[:, :, :3]) * visible
        bounds = (initial_bounds + 0.15 * torch.tanh(raw[:, :, 3:9])).clamp_min(0.001)
        flags = torch.sigmoid(raw[:, :, 9:13])
        edge_features = []
        for i, j in EDGES:
            edge_features.append(torch.cat([z[:, i], z[:, j], xyz[:, j] - xyz[:, i]], dim=-1))
        edge_input = torch.stack(edge_features, dim=1)
        graph = torch.sigmoid(self.edge_head(edge_input)).squeeze(-1)
        return torch.cat([xyz.reshape(-1, 12), bounds.reshape(-1, 24), flags[:, :, 0], flags[:, :, 1], flags[:, :, 2], flags[:, :, 3], graph], dim=1)

def associate_predictive(prior, candidates, colors, ages, initial=False):
    choices = []
    for i in range(4):
        gate = 0.025 if initial else min(0.075, 0.035 + 0.003 * ages[i])
        options = []
        for c in candidates:
            distance = float(np.linalg.norm(c['xyz'] - prior[i]))
            residual = float(c['residual'])
            if distance > gate:
                continue
            if residual > 0.012:
                continue
            color_penalty = 0.015 if colors[i] is not None and c['color'] != colors[i] else 0.0
            cost = distance + 2.0 * residual + color_penalty
            options.append((cost, c))
        options.sort(key=lambda x: x[0])
        choices.append(options[:5] + [(gate + 0.008, None)])
    best = None
    best_cost = float('inf')
    for combination in itertools.product(*choices):
        cost = sum((x[0] for x in combination))
        if cost >= best_cost:
            continue
        selected = [x[1] for x in combination if x[1] is not None]
        if len({c['left'] for c in selected}) != len(selected):
            continue
        if len({c['right'] for c in selected}) != len(selected):
            continue
        if any((np.linalg.norm(a['xyz'] - b['xyz']) < 0.015 for a, b in itertools.combinations(selected, 2))):
            continue
        best = combination
        best_cost = cost
    assert best is not None
    return [x[1] for x in best]

associate = associate_predictive

class ObservationModel(nn.Module):

    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (24, 32, 48, 48):
            layers.extend([nn.Conv2d(in_channels, channels, kernel_size=3, stride=2, padding=1), nn.GroupNorm(8, channels), nn.SiLU()])
            in_channels = channels
        self.encoder = nn.Sequential(*layers)
        self.image_head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 8, 128), nn.LayerNorm(128), nn.SiLU())
        self.decoder = nn.Sequential(nn.Linear(128 * 2 + 25, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, STATE_DIM))

    def forward(self, rgb, command):
        left = rgb[:, :, :, :128]
        right = rgb[:, :, :, 128:]
        combined = torch.cat([left, right], dim=0)
        encoded = self.image_head(self.encoder(combined))
        left_features, right_features = encoded.chunk(2, dim=0)
        raw = self.decoder(torch.cat([left_features, right_features, command], dim=1))
        return torch.cat([raw[:, XYZ], F.softplus(raw[:, BOUNDS]), torch.sigmoid(raw[:, CONT_DIM:])], dim=1)

class ContactWorldModel(nn.Module):

    def __init__(self, method):
        super().__init__()
        self.method = method
        self.encoder = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(128 + 25 + 125 + 3, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU())
        self.transition_head = nn.Linear(192, 9)
        self.motion_head = nn.Linear(192, 9)
        nn.init.zeros_(self.motion_head.weight)
        nn.init.zeros_(self.motion_head.bias)

    def forward(self, x, p, v, size, q, a, delta):
        local = self.encoder(torch.cat([x, p, v, size], dim=-1))
        context = local.mean(1, keepdim=True).expand(-1, 4, -1)
        if self.method == 'contact_no_action':
            a = torch.zeros_like(a)
            delta = torch.zeros_like(delta)
        command = (q - QMEAN) / QSTD
        u = torch.cat([command, a, delta], dim=-1)
        u = u[:, None].expand(-1, 4, -1)
        h = self.trunk(torch.cat([local, context, u], dim=-1))
        transition = self.transition_head(h).reshape(-1, 4, 3, 3).softmax(-1)
        next_p = torch.einsum('boi,boij->boj', p, transition)
        residual = self.motion_head(h).reshape(-1, 4, 3, 3)
        if self.method == 'mode_independent':
            motion = residual[:, :, :1].expand(-1, -1, 3, -1)
        elif self.method in ('contact_hybrid', 'contact_no_action'):
            anchor = torch.zeros_like(residual)
            anchor[:, :, 1, :] = delta[:, None, :]
            motion = anchor + residual
        else:
            motion = residual
        expert_positions = x[:, :, None, :] + motion
        next_x = (next_p[:, :, :, None] * expert_positions).sum(2)
        return (next_x, next_p, expert_positions)

class ContactResidual(nn.Module):

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.GRU(input_size=F_DIM, hidden_size=32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 + 128, 64), nn.SiLU(), nn.Linear(64, 9))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, history, action, logits, p, experts):
        b, k, o, f = history.shape
        if self.variant == 'instantaneous':
            history = history[:, -1:]
            k = 1
        history = history.permute(0, 2, 1, 3).reshape(b * o, k, f)
        _, hidden = self.encoder(history)
        hidden = hidden[-1].reshape(b, o, 32)
        if self.variant == 'temporal_action_blind':
            action = torch.zeros_like(action)
        action = action[:, None, :].expand(-1, o, -1)
        residual = self.head(torch.cat([hidden, action], dim=-1)).reshape(b, o, 3, 3)
        matrix = torch.softmax(logits + residual, dim=-1)
        next_p = torch.einsum('boi,boij->boj', p, matrix)
        next_x = (next_p[..., None] * experts).sum(dim=2)
        return (next_x, next_p, residual)

@torch.inference_mode()
def forward_batch(x, p, v, size, q, block, delta):
    args = [x, p, v, size, q, block, delta]
    tensors = [torch.as_tensor(value, dtype=torch.float32, device=DEVICE) for value in args]
    nx, np_, experts = model(*tensors)
    nx = nx.cpu().numpy()
    np_ = np_.cpu().numpy()
    experts = experts.cpu().numpy()
    assert np.isfinite(nx).all()
    assert np.isfinite(np_).all()
    assert np.isfinite(experts).all()
    assert np.allclose(np_.sum(-1), 1.0, atol=1e-05)
    return (nx, np_, experts)

@torch.inference_mode()
def transition(name, x, p, v, size, q, block, delta, history):
    captured = []

    def hook(module, inputs, output):
        captured.append(output.detach().cpu().numpy().reshape(-1, 4, 3, 3).copy())
    handle = transition_head.register_forward_hook(hook)
    try:
        base_x, base_p, experts = forward_batch(x, p, v, size, q, block.reshape(-1, 125), delta)
    finally:
        handle.remove()
    assert len(captured) == 1
    logits = captured[0]
    matrix = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    check_p = np.einsum('boi,boij->boj', p, matrix)
    assert np.allclose(check_p, base_p, atol=1e-05, rtol=0)
    if name == 'frozen_v1':
        return (base_x, base_p)
    action = np.concatenate([block.reshape(-1, 125), delta], axis=-1)
    inputs = [(history - mean) / std, action, logits, p, experts]
    nx, np_, _ = models[name](*[torch.as_tensor(a, dtype=torch.float32) for a in inputs])
    nx = nx.numpy()
    np_ = np_.numpy()
    assert np.isfinite(nx).all()
    assert np.isfinite(np_).all()
    assert np.allclose(np_.sum(-1), 1.0, atol=1e-05)
    return (nx, np_)

def command_update(q, block):
    q = np.asarray(q, dtype=np.float64).copy()
    for a in block:
        q = np.clip(q + scale * np.clip(a, -1, 1), low, high)
    return q

def normalize_prob(p):
    p = np.clip(np.asarray(p, dtype=np.float32), 0.0, 1.0)
    return p / p.sum(-1, keepdims=True).clip(1e-08)

def observation_modes(state):
    """
    Map existing frozen observation-head outputs to
    mutually exclusive contact probabilities.

    Ground truth is NOT an input.
    """
    held = np.clip(state[36:40], 0.0, 1.0)
    table = np.clip(state[40:44], 0.0, 1.0)
    ground = np.clip(state[44:48], 0.0, 1.0)
    incoming = np.zeros(4, dtype=np.float32)
    cursor = 52
    for lower in range(4):
        for upper in range(4):
            if lower == upper:
                continue
            incoming[upper] = max(incoming[upper], float(state[cursor]))
            cursor += 1
    assert cursor == 64
    support = np.maximum.reduce([table, ground, incoming]).clip(0.0, 1.0)
    p = np.stack([(1 - held) * support, held, (1 - held) * (1 - support)], axis=-1)
    return normalize_prob(p)

def history_token(front, incoming):
    snapshot = front.snapshot()
    local = np.concatenate([snapshot['x'], snapshot['p'], snapshot['v'], snapshot['size'], np.asarray(front.visible)[..., None], np.minimum(front.ages, 40)[..., None] / 40.0], axis=-1)
    global_features = np.concatenate([snapshot['q'], np.asarray(incoming).reshape(125)])
    token = np.concatenate([local, np.repeat(global_features[None], 4, axis=0)], axis=-1).astype(np.float32)
    assert token.shape == (4, 164)
    assert np.isfinite(token).all()
    return token

class StreamingFilter:

    def __init__(self, method):
        assert method in METHODS
        self.method = method
        self.belief = None
        self.velocity = torch.zeros((1, 12))
        self.colors = [None] * 4
        self.ages = np.zeros(4, dtype=np.int64)
        self.targets = None
        self.initial_bounds = None
        self.scale = None
        self.low = None
        self.high = None

    def normalized(self, targets):
        return (2 * (targets - self.low) / (self.high - self.low) - 1).astype(np.float32)

    @torch.inference_mode()
    def initialize(self, frame, targets, static, candidates, override=None):
        assert self.belief is None
        self.scale = np.asarray(static['action_scale'], dtype=np.float64)
        self.low = np.asarray(static['action_low'], dtype=np.float64)
        self.high = np.asarray(static['action_high'], dtype=np.float64)
        assert np.all(self.high > self.low)
        self.targets = np.asarray(targets, dtype=np.float64).copy()
        command = torch.from_numpy(self.normalized(self.targets)[None])
        assert override is None
        rgb = torch.from_numpy(frame.copy()).permute(2, 0, 1).contiguous().float()[None] / 255.0
        self.belief = cnn(rgb, command)
        self.initial_bounds = self.belief[0, BOUNDS].numpy().reshape(4, 6).copy()
        xyz = self.belief[0, XYZ].numpy().reshape(4, 3) * POSITION_SCALE
        matches = associate_predictive(xyz, candidates, self.colors, self.ages, initial=True)
        visible = np.zeros(4, dtype=bool)
        for i, candidate in enumerate(matches):
            if candidate is not None:
                self.colors[i] = candidate['color']
                visible[i] = True
        return self.result(self.belief, self.belief, visible, xyz)

    def result(self, prior, observation, visible, xyz):
        assert torch.isfinite(self.belief).all()
        return {'posterior': self.belief.numpy()[0].copy(), 'prior': prior.numpy()[0].copy(), 'measurements': observation.numpy()[0].copy(), 'visible': visible.copy(), 'measurement_xyz': xyz.copy()}

class ControllerContactFilter:

    def __init__(self, method, initial, stream, q):
        self.method = method
        self.state = initial['posterior'].copy()
        self.x = self.state[:12].reshape(4, 3).copy()
        self.p = observation_modes(self.state)
        self.v = np.zeros((4, 3), dtype=np.float32)
        self.bounds = stream.initial_bounds.copy()
        self.size = self.bounds.reshape(4, 2, 3).sum(1).astype(np.float32)
        assert np.all(self.size > 0)
        self.colors = list(stream.colors)
        self.ages = stream.ages.copy()
        self.q = np.asarray(q).copy()
        self.visible = initial['visible'].copy()

    def snapshot(self):
        return {k: getattr(self, k).copy() for k in ('x', 'p', 'v', 'size', 'q')}

    @torch.inference_mode()
    def advance(self, block, candidates):
        q_next = command_update(self.q, block)
        prior_x, prior_p = self.predict_temporal(self.method, self.x, self.p, self.v, self.size, self.q, block, q_next)
        prior_xyz = prior_x * SCALE
        matched = associate(prior_xyz, candidates, self.colors, self.ages)
        xyz = prior_xyz.copy()
        visible = np.zeros(4, dtype=bool)
        residual = np.full(4, 0.02, dtype=np.float32)
        for i, candidate in enumerate(matched):
            if candidate is None:
                self.ages[i] += 1
                continue
            xyz[i] = candidate['xyz']
            visible[i] = True
            residual[i] = candidate['residual']
            self.ages[i] = 0
            if self.colors[i] is None and residual[i] <= 0.008 and (np.linalg.norm(xyz[i] - prior_xyz[i]) <= 0.025):
                self.colors[i] = candidate['color']
        q_normalized = (2 * (q_next - low) / (high - low) - 1).astype(np.float32)
        displacement = xyz / SCALE - self.x
        features = np.concatenate([xyz / SCALE, displacement, self.bounds, visible[:, None].astype(float), np.minimum(self.ages[:, None], 40) / 40.0, residual[:, None] / 0.02, np.repeat(q_normalized[None], 4, axis=0), np.repeat(block.mean(0)[None], 4, axis=0)], axis=1).astype(np.float32)
        assert features.shape == (4, 65)
        observation = head(torch.from_numpy(features[None]))
        obs = observation[0].detach().cpu().numpy()
        assert obs.shape == (64,)
        w = FUSION * visible[:, None].astype(np.float32)
        new_x = w * obs[:12].reshape(4, 3) + (1 - w) * prior_x
        measured_p = observation_modes(obs)
        wc = MODE_FUSION * visible[:, None].astype(np.float32)
        new_p = normalize_prob(wc * measured_p + (1 - wc) * prior_p)
        self.v = new_x - self.x
        self.x = new_x.astype(np.float32)
        self.p = new_p
        self.q = q_next
        self.visible = visible
        return {'prior_x': prior_x.copy(), 'prior_p': prior_p.copy(), 'x': self.x.copy(), 'p': self.p.copy(), 'visible': visible.copy(), 'observation': obs.copy()}

class TemporalFilter(ControllerContactFilter):
    def __init__(self,*args):
        super().__init__(*args)
        token=history_token(self,np.zeros((5,25),dtype=np.float32))
        self.history=deque([token.copy() for _ in range(K)],maxlen=K)
    def predict_temporal(self,method,x,p,v,size,q,block,q_next):
        delta=((q_next[:3]-q[:3])/SCALE).astype(np.float32)
        nx,np_=transition('temporal_action_blind_2031',x[None],p[None],v[None],size[None],q[None],block[None],delta[None],np.stack(list(self.history))[None])
        return nx[0].copy(),normalize_prob(np_[0].copy())
    def advance(self,block,candidates):
        result=super().advance(block,candidates)
        self.history.append(history_token(self,block))
        return result

class ContactStreamAdapter:

    def __init__(self, method):
        self.method = method
        self.belief = None
        self.filter = None
        self.initial_bounds = None
        self.state = None
        self.latest_prior_p = None
        self.latest_p = None

    def initialize(self, frame, targets, static, candidates, override=None):
        assert self.filter is None
        assert override is None
        initializer = V['StreamingFilter']('analytical')
        initial = initializer.initialize(frame, targets, static, candidates)
        self.filter = TemporalFilter(self.method, initial, initializer, targets)
        self.initial_bounds = initializer.initial_bounds.copy()
        self.state = initial['posterior'].copy()
        self.belief = torch.from_numpy(self.state[None].copy())
        self.latest_p = self.filter.p.copy()
        self.latest_prior_p = self.latest_p.copy()
        return initial

    def advance(self, executed_block, expected_targets, candidates, missing=False):
        assert not missing
        assert self.filter is not None
        previous_state = self.state.copy()
        result = self.filter.advance(executed_block, candidates)
        error = float(np.max(np.abs(self.filter.q - expected_targets)))
        assert error <= 1e-06, error
        obs = result['observation']
        visible = result['visible']
        prior = previous_state.copy()
        prior[:12] = result['prior_x'].reshape(12)
        prior[36:40] = result['prior_p'][:, 1]
        posterior = previous_state.copy()
        posterior[:12] = result['x'].reshape(12)
        weight = V['FUSION'] * visible.astype(np.float32)[:, None]
        old_bounds = previous_state[12:36].reshape(4, 6)
        measured_bounds = obs[12:36].reshape(4, 6)
        bounds = weight * measured_bounds + (1 - weight) * old_bounds
        posterior[12:36] = np.maximum(bounds, 0.0).reshape(24)
        posterior[36:40] = result['p'][:, 1]
        assert np.isfinite(posterior).all()
        assert np.allclose(result['p'].sum(-1), 1.0, atol=1e-05)
        self.state = posterior
        self.belief = torch.from_numpy(posterior[None].copy())
        self.latest_prior_p = result['prior_p'].copy()
        self.latest_p = result['p'].copy()
        return {'posterior': posterior.copy(), 'prior': prior.copy(), 'measurements': obs.copy(), 'visible': visible.copy(), 'measurement_xyz': result['x'] * V['SCALE']}

class BaseBelief:
    def __init__(self,method):
        self.stream=ContactStreamAdapter(method)
V = dict(StreamingFilter=StreamingFilter,FUSION=FUSION,SCALE=SCALE,detect_frame=detect_frame,command_update=command_update)

class ImaginedEnv:

    def __init__(self, static, physical, scores, qpos, targets, step):
        for key, value in static.items():
            setattr(self, key, copy.deepcopy(value))
        self.elapsed_steps = int(step)
        self._physical = copy.deepcopy(physical)
        self._scores = copy.deepcopy(scores)
        self._qpos = np.asarray(qpos).copy()
        self._targets = np.asarray(targets).copy()
        self._anchor_targets = self._targets.copy()
        hand = np.asarray(physical['object_hand_contacts']) > 0
        ground = np.asarray(physical['object_ground_contacts']) > 0
        table = np.asarray(physical['object_table_support'], dtype=bool)
        support = np.asarray(physical['object_support'], dtype=bool).any(axis=0)
        self._held = hand & ~ground & ~table & ~support
        self.privileged_reads = 0
        self.score_reads = 0
        self.data_reads = 0

    @property
    def targets(self):
        return np.asarray(self._targets, dtype=float).copy()

    @property
    def data(self):
        self.data_reads += 1
        qpos = self._qpos.copy()
        qpos[np.asarray(self.qids[:3], dtype=int)] = self._targets[:3]
        return SimpleNamespace(qpos=qpos)

    def privileged(self):
        self.privileged_reads += 1
        observation = copy.deepcopy(self._physical)
        delta = self._targets[:3] - self._anchor_targets[:3]
        displacement = np.zeros_like(observation['object_pose'][:, :3])
        displacement[self._held] = delta
        observation['object_pose'][:, :3] += displacement
        observation['object_bounds'] += displacement[:, None, :]
        return observation

    def score(self, window=31):
        self.score_reads += 1
        if window not in self._scores:
            raise RuntimeError(f'Unexpected score window {window}')
        return copy.deepcopy(self._scores[window])

    def advance(self, action):
        a = np.clip(np.asarray(action), -1, 1)
        self._targets = np.clip(self._targets + np.asarray(self.action_scale) * a, np.asarray(self.low), np.asarray(self.high))
        self.elapsed_steps += 1

class ObservationOnlyStackingAgent:

    def __init__(self, method):
        assert method in METHODS
        self.method = method

    def reset(self, goal_frames, init_frame, seed=None):
        frame = np.asarray(init_frame, dtype=np.uint8)
        assert frame.shape == (128, 256, 3)
        self.goal_frames = np.asarray(goal_frames).copy() if goal_frames is not None else None
        self.ready = False
        self.t = 0
        self.records = []
        self.stopped = False
        print('[HOMING START]', self.method, 'steps', HOME_STEPS, flush=True)

    def initialize_after_homing(self, goal_frames, init_frame, seed=None):
        frame = np.asarray(init_frame, dtype=np.uint8)
        assert frame.shape == (128, 256, 3)
        holder = BaseBelief(self.method)
        self.stream = holder.stream
        self.q = HOME_FINAL.copy()
        self.pending = None
        self.t = HOME_STEPS
        self.stopped = False
        self.records = []
        self.history = deque(maxlen=8)
        self.static = {key: copy.deepcopy(CAL[key]) for key in ('action_scale', 'low', 'high', 'joint_names', 'qids', 'rotation')}
        filter_static = {'action_scale': self.static['action_scale'], 'action_low': self.static['low'], 'action_high': self.static['high']}
        initial = self.stream.initialize(frame, self.q, filter_static, V['detect_frame'](frame))
        self.state = initial['posterior'].copy()
        self.initial_frame = frame.copy()
        self.build_estimated_config()
        self.observe_geometry()
        detached = self.make_environment()
        try:
            self.policy = DeploymentPolicy(detached, mode='nominal', seed=0, recovery=True, max_retries=12, max_object_retries=2)
        except Exception:
            from cube_pick.mixed_stacking import MixedStackCollector
            print('\n[GRASP INITIALIZATION FAILURE]')
            for name in ('__init__', 'action'):
                print(inspect.getsource(getattr(MixedStackCollector, name)))
            raise
        print('[RGB INITIALIZATION]', self.method, 'estimated_order', self.policy.order, flush=True)

    def geometry(self):
        state = np.asarray(self.state)
        assert state.shape == (64,)
        xyz = (state[:12].reshape(4, 3) * SCALE).astype(float)
        offsets = np.maximum(state[12:36].reshape(4, 2, 3) * SCALE, 0.0).astype(float)
        bounds = np.stack([xyz - offsets[:, 0], xyz + offsets[:, 1]], axis=1)
        assert np.isfinite(bounds).all()
        return (xyz, bounds)

    def build_estimated_config(self):
        xyz, bounds = self.geometry()
        sizes = bounds[:, 1] - bounds[:, 0]
        front = self.stream.filter
        colors = list(front.colors)
        specs = []
        widths = np.array([0.05, 0.055, 0.06])
        for i in range(4):
            raw_width = float(np.mean(sizes[i, :2]))
            width = float(widths[np.argmin(np.abs(widths - raw_width))])
            height = float(CAL['height_catalog'][np.argmin(np.abs(CAL['height_catalog'] - sizes[i, 2]))])
            color = colors[i]
            material = next((m for m in CAL['materials'] if str(m).lower() == str(color).lower()), None)
            if material is None:
                material = CAL['materials'][0]
                print('[MATERIAL FALLBACK]', i, repr(color), material)
            shape = 'cube' if abs(width - height) < 1e-06 else 'cuboid'
            spec = ObjectSpec(shape, (width, width, height), material, tuple(xyz[i, :2]), 0.0)
            specs.append(spec)
            print('[ESTIMATED OBJECT]', i, 'color', repr(color), 'size_m', spec.size, 'material', material, 'xyz_m', xyz[i].round(4).tolist())
        objects = tuple(specs) if isinstance(CAL['config'].objects, tuple) else specs
        config_updates = {'objects': objects}
        available_fields = {field.name for field in fields(CAL['config'])}
        visual_updates = {'cube_x': float(xyz[0, 0]), 'cube_y': float(xyz[0, 1]), 'cube_yaw': 0.0, 'cube_edge': float(specs[0].size[0])}
        for key, value in visual_updates.items():
            if key in available_fields:
                config_updates[key] = value
        self.config = replace(CAL['config'], **config_updates)
        self.static['config'] = self.config

    def observe_geometry(self):
        xyz, bounds = self.geometry()
        p = np.asarray(self.stream.latest_p).copy()
        assert p.shape == (4, 3)
        assert np.isfinite(p).all()
        held_p = p[:, 1]
        held = held_p >= 0.5
        ground = (np.asarray(self.state[44:48]) >= 0.5) & ~held
        lower = bounds[:, 0]
        upper = bounds[:, 1]
        table_touch = (np.abs(lower[:, 2]) <= 0.008) & ~ground
        table_support = table_touch & ~held
        graph = np.zeros((4, 4), dtype=bool)
        contacts = np.zeros((4, 4), dtype=np.int32)
        for support in range(4):
            for target in range(4):
                if support == target:
                    continue
                if xyz[target, 2] <= xyz[support, 2]:
                    continue
                overlap = np.maximum(0.0, np.minimum(upper[support, :2], upper[target, :2]) - np.maximum(lower[support, :2], lower[target, :2]))
                target_area = np.prod(np.maximum(upper[target, :2] - lower[target, :2], 0.001))
                overlap_fraction = np.prod(overlap) / target_area
                gap = lower[target, 2] - upper[support, 2]
                touching = -0.012 <= gap <= 0.008 and overlap_fraction >= 0.2
                if touching:
                    contacts[support, target] = 1
                    contacts[target, support] = 1
                    if not held[target] and (not held[support]) and (not ground[target]) and (not ground[support]):
                        graph[support, target] = True
        pose = np.zeros((4, 7), dtype=float)
        pose[:, :3] = xyz
        pose[:, 3] = 1.0
        self.physical = {'object_pose': pose, 'object_bounds': bounds, 'object_contacts': contacts, 'object_hand_contacts': held.astype(np.int32), 'object_ground_contacts': ground.astype(np.int32), 'object_table_contacts': table_touch.astype(np.int32), 'object_table_support': table_support, 'object_support': graph}
        chain = self.estimate_stack(xyz, bounds, table_support, graph, ground)
        self.history.append({'step': self.t, 'chain': chain, 'xyz': xyz.copy(), 'bounds': bounds.copy()})

    def estimate_stack(self, xyz, bounds, table, graph, ground):
        goal = np.array([self.config.goal_x, self.config.goal_y])
        inside = np.all(np.abs(xyz[:, :2] - goal) <= self.config.goal_half_width, axis=1)
        valid = inside & ~ground
        paths = []

        def visit(chain):
            paths.append(chain.copy())
            last = chain[-1]
            for j in range(4):
                if valid[j] and graph[last, j] and (j not in chain):
                    visit(chain + [j])
        for i in range(4):
            if valid[i] and table[i]:
                visit([i])
        if not paths:
            return []
        return max(paths, key=lambda path: (bounds[path[-1], 1, 2], len(path)))

    def estimated_score(self, window):
        n = max(1, int(np.ceil(window / STRIDE)))
        records = list(self.history)
        if len(records) < n:
            chain = []
        else:
            records = records[-n:]
            chain = list(records[-1]['chain'])
            for r in records:
                common = 0
                for i, j in zip(chain, r['chain']):
                    if i != j:
                        break
                    common += 1
                chain = chain[:common]
            for k, obj in enumerate(chain):
                positions = np.stack([r['xyz'][obj] for r in records])
                motion = np.max(np.linalg.norm(positions - positions[-1], axis=-1))
                if motion > 0.008:
                    chain = chain[:k]
                    break
        height = float(self.physical['object_bounds'][chain[-1], 1, 2]) if chain else 0.0
        return {'object_indices': list(map(int, chain)), 'object_count': len(chain), 'height_m': max(0.0, height)}

    def make_environment(self):
        qpos = np.zeros(CAL['qpos_dimension'], dtype=float)
        qpos[np.asarray(self.static['qids'], dtype=int)] = self.q
        scores = {w: self.estimated_score(w) for w in (1, 21, 31)}
        return ImaginedEnv(static=self.static, physical=self.physical, scores=scores, qpos=qpos, targets=self.q, step=self.t)

    def park_action(self, q):
        target = q.copy()
        target[2] = 0.7
        if q[2] >= 0.65:
            target[:2] = [-0.35, -0.25]
        target = np.clip(target, self.static['low'], self.static['high'])
        a = (target - q) / self.static['action_scale']
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def step(self, frame):
        frame = np.asarray(frame, dtype=np.uint8)
        assert frame.shape == (128, 256, 3)
        if not self.ready:
            if self.t < HOME_STEPS:
                assert self.t % STRIDE == 0
                block = HOME_BLOCKS[self.t // STRIDE].copy()
                self.t += STRIDE
                assert block.shape == (5, 25)
                assert block.dtype == np.float32
                return block
            assert self.t == HOME_STEPS
            self.initialize_after_homing(self.goal_frames, frame, seed=None)
            self.ready = True
            print('[PASS] Observation-only agent initialized after homing', self.method, self.t, flush=True)
        if self.pending is None:
            assert self.t == HOME_STEPS
            assert np.array_equal(frame, self.initial_frame)
        else:
            result = self.stream.advance(self.pending, self.q, V['detect_frame'](frame))
            self.state = result['posterior'].copy()
            self.observe_geometry()
        detached = self.make_environment()
        block = []
        labels = []
        for j in range(STRIDE):
            if self.stopped or self.t + j >= MAX_STEPS - 50:
                self.stopped = True
                a = self.park_action(detached.targets)
                label = 'park'
            else:
                a, label = self.policy.action(detached, self.t + j)
                if a is None:
                    self.stopped = True
                    a = self.park_action(detached.targets)
                    label = 'park'
            a = np.asarray(a, dtype=np.float32)
            assert a.shape == (25,)
            assert np.isfinite(a).all()
            assert np.max(np.abs(a)) <= 1.00001
            block.append(a.copy())
            labels.append(str(label))
            detached.advance(a)
        block = np.stack(block)
        q_next = V['command_update'](self.q, block)
        assert np.allclose(q_next, detached.targets, atol=1e-07, rtol=0)
        self.records.append({'step': self.t, 'phase': str(self.policy.phase), 'estimated_score': self.estimated_score(31), 'held_p': self.stream.latest_p[:, 1].tolist(), 'xyz': self.physical['object_pose'][:, :3].tolist(), 'labels': labels})
        self.q = q_next
        self.pending = block.copy()
        self.t += STRIDE
        assert block.shape == (5, 25)
        assert block.dtype == np.float32
        return block

original_observe = ObservationOnlyStackingAgent.observe_geometry
base_score = ObservationOnlyStackingAgent.estimated_score
base_make = ObservationOnlyStackingAgent.make_environment

@wraps(original_observe)
def augmented_observe(self, *args, **kwargs):
    result = original_observe(self, *args, **kwargs)
    stats['geometry_updates'] += 1
    cached = getattr(self.stream, CACHE, None)
    if cached is None:
        stats['no_measurement_updates'] += 1
        return result
    t = int(self.t)
    if cached['consumed_step'] is None:
        cached['consumed_step'] = t
    elif cached['consumed_step'] != t:
        stats['stale_measurement_skips'] += 1
        return result
    stats['measurement_geometry_updates'] += 1
    physical = self.physical
    xyz = np.asarray(physical['object_pose'])[:, :3]
    bounds = np.asarray(physical['object_bounds'])
    original_graph = np.asarray(physical['object_support'], dtype=bool)
    graph = original_graph.copy()
    table = np.asarray(physical['object_table_support'], dtype=bool)
    ground = np.asarray(physical['object_ground_contacts']).astype(bool)
    held = np.asarray(physical['object_hand_contacts']).astype(bool)
    visible = cached['visible']
    learned = cached['graph']
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    added = 0
    for support in range(4):
        for target in range(4):
            if support == target:
                continue
            if graph[support, target]:
                continue
            stats['missing_geometry_candidates'] += 1
            if not (visible[support] and visible[target]):
                stats['rejected_occlusion'] += 1
                continue
            if held[support] or held[target] or ground[support] or ground[target]:
                stats['rejected_contact_mode'] += 1
                continue
            if xyz[target, 2] <= xyz[support, 2]:
                stats['rejected_vertical_order'] += 1
                continue
            overlap = np.maximum(0.0, np.minimum(upper[support, :2], upper[target, :2]) - np.maximum(lower[support, :2], lower[target, :2]))
            target_area = np.prod(np.maximum(upper[target, :2] - lower[target, :2], 0.001))
            fraction = np.prod(overlap) / target_area
            if fraction < MIN_OVERLAP:
                stats['rejected_overlap'] += 1
                continue
            gap = lower[target, 2] - upper[support, 2]
            if not MIN_GAP <= gap <= MAX_GAP:
                stats['rejected_gap'] += 1
                continue
            graph[support, target] = True
            added += 1
    assert np.all(graph[original_graph])
    assert not np.any(np.diag(graph))
    if added == 0:
        return result
    stats['added_support_edges'] += added
    stats['augmented_geometry_updates'] += 1
    assert len(self.history) > 0
    record = self.history[-1]
    assert int(record['step']) == t
    old_chain = list(record['chain'])
    physical['object_support'] = graph
    new_chain = self.estimate_stack(xyz, bounds, table, graph, ground)
    record['chain'] = new_chain
    if list(new_chain) != old_chain:
        stats['changed_stack_chains'] += 1
        if len(new_chain) > len(old_chain):
            stats['extended_stack_chains'] += 1
        elif len(new_chain) < len(old_chain):
            stats['shortened_stack_chains'] += 1
        else:
            stats['changed_equal_length_chains'] += 1
        if stats['changed_stack_chains'] <= 10:
            print('[RELATIONAL CHAIN UPDATE]', json.dumps({'step': t, 'old_chain': list(map(int, old_chain)), 'new_chain': list(map(int, new_chain)), 'added_edges': added}), flush=True)
    return result

original_relaxed_observe = augmented_observe

def get_state(policy):
    state = getattr(policy, STATE_ATTR, None)
    if state is None:
        state = {'protected': np.zeros(4, dtype=bool), 'outside_streak': np.zeros(4, dtype=int), 'deferred': set(), 'last_step': None}
        setattr(policy, STATE_ATTR, state)
    return state

def update_protection(state, visible, inside, held, ground):
    visible = np.asarray(visible, dtype=bool)
    inside = np.asarray(inside, dtype=bool)
    held = np.asarray(held, dtype=bool)
    ground = np.asarray(ground, dtype=bool)
    for x in (visible, inside, held, ground):
        assert x.shape == (4,)
    before = state['protected'].copy()
    for i in range(4):
        if not visible[i]:
            state['outside_streak'][i] = 0
            continue
        if inside[i]:
            state['outside_streak'][i] = 0
            if not held[i] and (not ground[i]):
                state['protected'][i] = True
        elif state['protected'][i]:
            state['outside_streak'][i] += 1
            if state['outside_streak'][i] >= 2:
                state['protected'][i] = False
                state['outside_streak'][i] = 0
        else:
            state['outside_streak'][i] = 0
    acquired = np.flatnonzero(~before & state['protected']).tolist()
    released = np.flatnonzero(before & ~state['protected']).tolist()
    return (acquired, released)

def protected_observe(self, *args, **kwargs):
    result = original_relaxed_observe(self, *args, **kwargs)
    policy = getattr(self, 'policy', None)
    if policy is None:
        return result
    assert isinstance(policy, Policy)
    cached = getattr(self.stream, CACHE, None)
    t = int(self.t)
    if cached is None:
        return result
    if cached['consumed_step'] != t:
        return result
    state = get_state(policy)
    if state['last_step'] == t:
        return result
    state['last_step'] = t
    physical = self.physical
    xyz = np.asarray(physical['object_pose'])[:, :3]
    held = np.asarray(physical['object_hand_contacts']).astype(bool)
    ground = np.asarray(physical['object_ground_contacts']).astype(bool)
    visible = np.asarray(cached['visible'], dtype=bool).reshape(4)
    goal = np.array([self.config.goal_x, self.config.goal_y])
    inside = np.all(np.abs(xyz[:, :2] - goal) <= self.config.goal_half_width, axis=1)
    acquired, released = update_protection(state, visible, inside, held, ground)
    protection_stats['belief_updates'] += 1
    protection_stats['acquired_objects'] += len(acquired)
    protection_stats['released_objects'] += len(released)
    protection_stats['protected_object_blocks'] += int(state['protected'].sum())
    protection_stats['protected_occluded_blocks'] += int((state['protected'] & ~visible).sum())
    if acquired or released:
        protection_events.append({'event': 'protection_update', 'step': t, 'acquired': acquired, 'released': released, 'protected': np.flatnonzero(state['protected']).tolist(), 'visible': visible.tolist(), 'inside_goal': inside.tolist()})
    return result

def protected_recover(self,env):

    # Never apply this implementation to a real
    # privileged simulation controller.

    assert isinstance(env,ImaginedEnv),type(env)

    protection_stats["recovery_calls"] += 1

    if self.retries >= self.max_retries:

        protection_stats["recovery_budget_exhausted"] += 1
        return False

    assert set(self.rank) == set(range(4))

    state = get_state(self)

    # The original interface name is "privileged".
    # Here it belongs exclusively to ImaginedEnv,
    # which contains observation-derived estimates.

    physical = env.privileged()

    stable = sorted(
        env.score()["object_indices"],
        key=lambda i:physical[
            "object_bounds"
        ][i,1,2],
    )

    stable = list(map(int,stable))

    failed_object = int(self.index)

    self.object_retries[self.index] += 1

    original_universe = set(
        range(len(self.order))
    )

    # Preserve original behavior except that objects
    # explicitly deferred by this intervention remain
    # available for later reconsideration.

    universe = set(self.rank)

    assert universe == set(range(4))

    if universe != original_universe:

        protection_stats[
            "candidate_universe_corrections"
        ] += 1

    def eligible(i):

        return (
            i not in stable
            and physical[
                "object_ground_contacts"
            ][i] == 0
            and self.object_retries[i]
                <= self.max_object_retries
        )

    original_candidates = sorted(
        (
            i for i in original_universe
            if eligible(i)
        ),
        key=self.rank.get,
    )

    available = sorted(
        (
            i for i in universe
            if eligible(i)
        ),
        key=self.rank.get,
    )

    blocked = [
        i for i in available
        if state["protected"][i]
    ]

    candidates = [
        i for i in available
        if not state["protected"][i]
    ]

    state["deferred"].update(blocked)

    reconsidered = [
        i for i in candidates
        if i in state["deferred"]
    ]

    changed = (
        candidates != original_candidates
    )

    protection_stats["blocked_candidate_count"] += len(
        blocked
    )

    protection_stats["reconsidered_candidates"] += len(
        reconsidered
    )

    if blocked:
        protection_stats["recoveries_with_protection"] += 1

    if changed:
        protection_stats["changed_recovery_decisions"] += 1

    record = {
        "event":"recovery_decision",
        "step":int(env.elapsed_steps),
        "failed_object":failed_object,
        "stable":stable,
        "original_candidates":original_candidates,
        "original_universe":sorted(original_universe),
        "corrected_universe":sorted(universe),
        "protected":np.flatnonzero(
            state["protected"]
        ).tolist(),
        "blocked":blocked,
        "remaining_candidates":candidates,
        "reconsidered":reconsidered,
        "deferred":sorted(state["deferred"]),
        "changed":changed,
    }

    protection_events.append(record)

    if changed:

        print(
            "[PROTECTED RECOVERY]",
            json.dumps(record),
            flush=True,
        )

    if not candidates:

        if original_candidates:

            protection_stats[
                "stops_without_safe_candidate"
            ] += 1

        return False

    # Exact original recovery behavior from this
    # point onward.

    self.retries += 1

    self.events.append(dict(
        step=env.elapsed_steps,
        phase="recovery",
        retry=self.retries,
        failed_object=failed_object,
        stable=stable,
        candidates=list(map(int,candidates)),
    ))

    self.order = [
        int(i) for i in stable+candidates
    ]

    self.profiles.order = self.order.copy()
    self.profiles.active_cycle = -1

    self.cursor = len(stable)
    self.done = False
    self.mode = "nominal"

    super(Policy,self).transition(env,"select")

    return True

def mask(indices):
    a = np.zeros(4, dtype=np.float32)
    for i in indices:
        i = int(i)
        assert 0 <= i < 4
        a[i] = 1.0
    return a

def score_mask(score):
    return mask(score['object_indices'])

class Verifier(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def features(agent, original):
    captured = capture_live(agent)
    state = captured['state']
    xyz = np.asarray(captured['geometry']['xyz'], dtype=np.float64)
    bounds = np.asarray(captured['geometry']['bounds'], dtype=np.float64)
    assert xyz.shape == (4, 3)
    assert bounds.shape == (4, 2, 3)
    sizes = bounds[:, 1] - bounds[:, 0]
    goal = np.array([0.16, 0.0, 0.0])
    q = np.asarray(state['q'], dtype=np.float64).copy()
    assert q.shape == (25,)
    q[:3] /= 0.1
    p = np.asarray(state['p'])
    v = np.asarray(state['v'])
    visible = np.asarray(state['visible'])
    ages = np.asarray(state['ages'])
    scale = float(captured['scale'])
    physical = agent.physical
    graph = np.asarray(physical['object_support'], dtype=float)
    table = np.asarray(physical['object_table_support'], dtype=float)
    hand = np.asarray(physical['object_hand_contacts'], dtype=float)
    ground = np.asarray(physical['object_ground_contacts'], dtype=float)
    protected_mask = np.asarray(get_state(agent.policy)['protected'], dtype=float)
    score1 = score_mask(base_score(agent, 1))
    score21 = score_mask(original)
    score31 = score_mask(base_score(agent, 31))
    recent = list(agent.history)[-8:]
    history_masks = np.stack([mask(r['chain']) for r in recent]) if recent else np.zeros((1, 4))
    membership_frequency = history_masks.mean(axis=0)
    policy = agent.policy
    phase = str(policy.phase)
    if phase not in PHASES:
        phase = 'other'
    phase_id = PHASES.index(phase)
    phase_vector = np.zeros(len(PHASES), dtype=float)
    phase_vector[phase_id] = 1.0
    selected = getattr(policy, 'index', -1)
    selected = int(selected) if selected is not None else -1
    g_rows = []
    t_rows = []
    for i in range(4):
        neighbors = sorted((j for j in range(4) if j != i), key=lambda j: (float(np.linalg.norm(xyz[j] - xyz[i])), j))
        relational_geometry = []
        relational_belief = []
        for j in neighbors:
            intersection = np.maximum(0.0, np.minimum(bounds[i, 1, :2], bounds[j, 1, :2]) - np.maximum(bounds[i, 0, :2], bounds[j, 0, :2]))
            overlap = float(intersection.prod() / max(1e-08, min(sizes[i, :2].prod(), sizes[j, :2].prod())))
            relational_geometry.extend([*(xyz[j] - xyz[i]) / 0.1, *sizes[j] / 0.1, (bounds[i, 0, 2] - bounds[j, 1, 2]) / 0.1, (bounds[j, 0, 2] - bounds[i, 1, 2]) / 0.1, overlap, score21[j]])
            relational_belief.extend([graph[j, i], graph[i, j], *p[j], visible[j], protected_mask[j]])
        geometry = np.r_[(xyz[i] - goal) / 0.1, ((bounds[i] - goal) / 0.1).reshape(-1), sizes[i] / 0.1, np.linalg.norm(xyz[i, :2] - goal[:2]) / 0.1, score1[i], score21[i], score31[i], membership_frequency[i], score21.sum() / 4.0, float(i == selected), float(policy.cursor) / 4.0, float(policy.retries) / 3.0, float(agent.t) / 1800.0, phase_vector, q, relational_geometry]
        temporal = np.r_[geometry, p[i], v[i] * scale / 0.1, float(visible[i]), np.log1p(max(float(ages[i]), 0.0)), table[i], hand[i], ground[i], protected_mask[i], relational_belief]
        g_rows.append(geometry)
        t_rows.append(temporal)
    g = np.stack(g_rows).astype(np.float32)
    t = np.stack(t_rows).astype(np.float32)
    assert g.shape[0] == t.shape[0] == 4
    assert np.isfinite(g).all()
    assert np.isfinite(t).all()
    return (g, t, score21, phase_id)

def corrected_membership_score(agent, original, membership):
    membership = np.asarray(membership, dtype=bool)
    original_mask = score_mask(original).astype(bool)
    if np.array_equal(membership, original_mask):
        return original
    bounds = np.asarray(agent.physical['object_bounds'])
    chain = sorted(np.flatnonzero(membership).tolist(), key=lambda i: (float(bounds[i, 1, 2]), i))
    height = max(0.0, float(bounds[chain[-1], 1, 2])) if chain else 0.0
    return {'object_indices': chain, 'object_count': len(chain), 'height_m': height}

def apply_thresholds(prob, baseline, add, remove):
    baseline = np.asarray(baseline, dtype=bool)
    return np.where(baseline, prob > remove, prob >= add)

def capture_live(agent):
    front=agent.stream.filter
    state=front.snapshot()
    state['visible']=front.visible.copy()
    state['ages']=front.ages.copy()
    xyz=agent.physical['object_pose'][:,:3].copy()
    bounds=agent.physical['object_bounds'].copy()
    assert np.max(np.abs(SCALE*state['x']-xyz)) <= 1e-4
    np.testing.assert_allclose(state['q'],agent.q,atol=1e-6,rtol=0)
    return dict(state=state,scale=SCALE,geometry=dict(xyz=xyz,bounds=bounds))

base_select = Policy.select
base_transition = Policy.transition
base_action = Policy.action
runtime = {}
guard = {}

def select_hook(self, env):
    base_select(self, env)
    guard['attempt'] = None
    if self.done:
        return
    feat = runtime.get('captured')
    if feat is None:
        return
    i = int(self.index)
    xyz = np.asarray(feat['xyz'], dtype=float)
    assert xyz.shape == (4, 3)
    assert np.isfinite(xyz).all()
    guard['attempt'] = {'object': i, 'selection_step': int(env.elapsed_steps), 'initial_observation_step': int(runtime['expected_step']), 'initial_z': float(xyz[i, 2]), 'lift_step': None, 'checked': False}

def transition_hook(self, env, phase, **extra):
    result = base_transition(self, env, phase, **extra)
    attempt = guard.get('attempt')
    if phase == 'lift' and self.phase == 'lift' and (attempt is not None) and (int(self.index) == attempt['object']):
        attempt['lift_step'] = int(env.elapsed_steps)
        attempt['checked'] = False
    return result

def action_hook(self, env, t):
    attempt = guard.get('attempt')
    feat = runtime.get('captured')
    if not self.done and self.phase == 'lift' and (attempt is not None) and (attempt['lift_step'] is not None) and (not attempt['checked']) and (feat is not None) and (int(self.index) == attempt['object']) and (int(t) == int(runtime['expected_step'])):
        lift_step = attempt['lift_step']
        decision_step = 5 * ((lift_step + EARLY_TICKS + 4) // 5)
        if int(t) >= decision_step:
            attempt['checked'] = True
            i = int(self.index)
            xyz = np.asarray(feat['xyz'], dtype=float)
            assert xyz.shape == (4, 3)
            rise = float(xyz[i, 2] - attempt['initial_z'])
            assert np.isfinite(rise)
            flag = rise < RISE_THRESHOLD_M
            event = {'object': i, 'selection_step': attempt['selection_step'], 'lift_step': lift_step, 'decision_step': int(t), 'estimated_rise_mm': 1000 * rise, 'would_flag': bool(flag), 'intervened': bool(flag and guard['enabled'])}
            guard['events'].append(event)
            if event['intervened']:
                print('[EARLY FAILED LIFT]', json.dumps(event), flush=True)
                self.transition(env, 'failed_grasp', reason='early_visual_lift_failure')
    return base_action(self, env, t)

class DeploymentPolicy(Policy):
    recover=protected_recover
    select=select_hook
    transition=transition_hook
    action=action_hook

class FrozenAgent(ObservationOnlyStackingAgent):
    def initialize_after_homing(self,*args,**kwargs):
        self.initializing=True
        try:
            return super().initialize_after_homing(*args,**kwargs)
        finally:
            self.initializing=False
    def observe_geometry(self):
        # Cache exactly the same visibility evidence as the original wrapper.
        # It is absent during RGB initialization.
        return protected_observe(self)
    def estimated_score(self,window):
        original=base_score(self,window)
        if not getattr(self,'inside_make',False) or window != 21 or getattr(self,'initializing',False):
            return original
        g,t,baseline,phase=features(self,original)
        with torch.inference_mode():
            z=np.clip((t-verifier_mean)/verifier_scale,-8.,8.)
            prob=torch.sigmoid(verifier(torch.from_numpy(z.astype(np.float32)))).numpy().reshape(4)
        corrected=apply_thresholds(prob,baseline,add_threshold,remove_threshold)
        return corrected_membership_score(self,original,corrected)
    def make_environment(self):
        if not getattr(self,'initializing',False):
            assert runtime['expected_step']==int(self.t)
            runtime['captured']={'xyz':self.physical['object_pose'][:,:3].copy()}
        self.inside_make=True
        try:
            return base_make(self)
        finally:
            self.inside_make=False
    def step(self,frame):
        runtime.update(expected_step=int(self.t),captured=None)
        return super().step(frame)

# The cache wrapper uses the already produced RGB measurement outputs.
_original_stream_advance=ContactStreamAdapter.advance
def _capture_stream(self,*args,**kwargs):
    result=_original_stream_advance(self,*args,**kwargs)
    graph=np.zeros((4,4),dtype=np.float32)
    graph[MASK]=np.clip(np.asarray(result['measurements'])[52:64],0.,1.)
    setattr(self,CACHE,dict(graph=graph,visible=np.asarray(result['visible'],dtype=bool).copy(),consumed_step=None))
    return result
ContactStreamAdapter.advance=_capture_stream

_loaded=False

def load_components():
    global _loaded,CAL,HOME_BLOCKS,HOME_FINAL,HOME_STEPS,camera_env,scale,low,high,cnn,head,QMEAN,QSTD,model,transition_head,models,mean,std,verifier,verifier_mean,verifier_scale,add_threshold,remove_threshold
    if _loaded: return
    d=json.loads(CAL_PATH.read_text())
    camera_env=d['cameras']
    CAL={k:np.asarray(d[k],dtype=np.float64) for k in ('action_scale','low','high','rotation','initial_targets','initial_xy_samples','height_catalog')}
    CAL['qids']=np.asarray(d['qids'],dtype=int)
    for k in ('joint_names','qpos_dimension','materials'): CAL[k]=d[k]
    # Placeholder objects are discarded before the controller is constructed.
    CAL['config']=MixedSceneConfig(seed=0,cube_edge=.055,cube_mass=.1,cube_friction=.7,cube_x=0.,cube_y=0.,cube_yaw=0.,goal_x=d['goal_x'],goal_y=d['goal_y'],cube_rgb=[.5]*3,table_rgb=[.3]*3,light_scale=1.,objects=[ObjectSpec('cube',(.055,)*3,'blue',(0.,0.))],time_limit=180.,goal_half_width=d['goal_half_width'],task_version=2)
    HOME_BLOCKS=np.asarray(d['home_blocks'],dtype=np.float32)
    HOME_FINAL=np.asarray(d['home_final'],dtype=np.float64)
    HOME_STEPS=len(HOME_BLOCKS)*STRIDE
    assert HOME_STEPS==160 and HOME_BLOCKS.shape==(32,5,25)
    scale,low,high=CAL['action_scale'],CAL['low'],CAL['high']
    def load_state(net,path,key):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(ck[key],strict=True)
        return net.eval().requires_grad_(False)
    cnn=load_state(ObservationModel(),WM/'full_stack_belief_v1/20261127T004626Z/observation_model.pt','model')
    head=load_state(MeasurementHead(),WM/'object_centric_belief_v2/20261127T005510Z/measurement_head.pt','model')
    ck=torch.load(WM/'contact_mode_world_model_v1/20261127T031534Z/contact_hybrid.pt',map_location='cpu',weights_only=True)
    QMEAN,QSTD=ck['q_mean'],ck['q_std']
    model=ContactWorldModel('contact_hybrid')
    model.load_state_dict(ck['model'],strict=True); model.eval().requires_grad_(False)
    transition_head=model.transition_head
    # This is the locally trained, trusted residual checkpoint, with numpy metadata.
    ck=torch.load(WM/'contact_mode_temporal_multistep_v1/20261127T044459Z/temporal_action_blind/2031/residual.pt',map_location='cpu',weights_only=False)
    assert ck['variant']=='temporal_action_blind' and ck['seed']==2031 and ck['history_length']==8 and ck['feature_dim']==164
    mean=np.asarray(ck['feature_mean']); std=np.asarray(ck['feature_std'])
    net=ContactResidual('temporal_action_blind'); net.load_state_dict(ck['state_dict'],strict=True); net.eval().requires_grad_(False)
    models={'temporal_action_blind_2031':net}
    ck=torch.load(WM/'learned_stack_verification_v1/20261128T010731Z_repair_20261128T010943Z/temporal_verifier.pt',map_location='cpu',weights_only=True)
    assert ck['input_dim']==124
    verifier=Verifier(124); verifier.load_state_dict(ck['state_dict'],strict=True); verifier.eval().requires_grad_(False)
    verifier_mean,verifier_scale=ck['mean'].numpy(),ck['scale'].numpy()
    add_threshold,remove_threshold=float(ck['add_threshold']),float(ck['remove_threshold'])
    _loaded=True

class StructuredOfficialAgent:
    def __init__(self):
        # Original live inference was CPU; the official evaluator still runs on
        # the specified GPU for environment rendering and baseline comparisons.
        torch.set_num_threads(2)
        load_components()
        self.core=None
    def reset(self,episode_seed=None):
        # Ignore the seed completely. No scene reconstruction.
        self.core=FrozenAgent('contact_hybrid')
        self.started=False
        stats.clear(); protection_stats.clear(); protection_events.clear()
        guard.clear(); guard.update(enabled=True,attempt=None,events=[])
        runtime.clear()
    def step(self,frame):
        if not self.started:
            self.core.reset(np.empty((0,128,256,3),dtype=np.uint8),frame,seed=None)
            self.started=True
        return self.core.step(frame)

