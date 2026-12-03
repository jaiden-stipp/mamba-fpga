"""Independent NumPy FP32-feedback oracle for the matched storage control.

The existing FP16 oracle is called unchanged. The FP32 control has a distinct
state-feedback contract, so it receives separately generated exact goldens.
Neither RTL functions nor RTL results are used to calculate expected values.
"""
import hashlib
import math
import numpy as np


def fp32_case(base, stage, rank, traces):
    info = base.build_case(stage, rank, traces)
    data, trace_path = base.dataset(rank, traces)
    n, p, tokens = base.N, base.P, base.TOKENS
    phase = np.zeros(n // 4, dtype=np.int64)
    state = np.zeros((p, n), dtype=np.float32)
    previous_k = np.zeros((rank, n), dtype=np.float32)
    previous_v = np.zeros((rank, p), dtype=np.float32)
    high_state = np.zeros((p, n), dtype=np.float64)
    high_k = np.zeros((rank, n), dtype=np.float64)
    high_v = np.zeros((rank, p), dtype=np.float64)
    cos = np.rint(np.cos(np.arange(256) * math.tau / 256) * 127).astype(np.float32) / np.float32(127)
    sin = np.rint(np.sin(np.arange(256) * math.tau / 256) * 127).astype(np.float32) / np.float32(127)
    writes, outputs, high_outputs = [], [], []

    def add(a, b):
        return np.add(a, b, dtype=np.float32)

    def mul(a, b):
        return np.multiply(a, b, dtype=np.float32)

    def word(x):
        return int(np.asarray(x, dtype=np.float32).view(np.uint32))

    for t in range(tokens):
        if t == 32:
            phase[:] = 0
            state[:] = 0
            previous_k[:] = 0
            previous_v[:] = 0
            high_state[:] = 0
            high_k[:] = 0
            high_v[:] = 0
        a, b, g, d = [np.float32(data[k][t]) for k in ('alpha', 'beta', 'gamma', 'skip')]
        q, k, v = data['q'][t].copy(), data['k'][t].copy(), data['v'][t]
        hq, hk = q.astype(np.float64), k.astype(np.float64)
        phase = (phase + data['increment'][t]) & 65535
        addresses = np.rint(phase / 256).astype(np.int64) & 255
        for r in range(rank):
            for pair in range(n // 4):
                lo, hi = (pair, pair + n // 2) if rank > 1 else (2 * pair, 2 * pair + 1)
                qx, qy, kx, ky = q[r, lo], q[r, hi], k[r, lo], k[r, hi]
                c, s = cos[addresses[pair]], sin[addresses[pair]]
                q[r, lo], q[r, hi] = add(mul(qx, c), mul(qy, -s)), add(mul(qx, s), mul(qy, c))
                k[r, lo], k[r, hi] = add(mul(kx, c), mul(ky, -s)), add(mul(kx, s), mul(ky, c))
                hc, hs = math.cos(phase[pair] * math.tau / 65536), math.sin(phase[pair] * math.tau / 65536)
                hq[r, lo], hq[r, hi] = float(qx) * hc - float(qy) * hs, float(qx) * hs + float(qy) * hc
                hk[r, lo], hk[r, hi] = float(kx) * hc - float(ky) * hs, float(kx) * hs + float(ky) * hc
        y = np.zeros((rank, p), dtype=np.float32)
        next_state = np.empty_like(state)
        for channel in range(p):
            for coordinate in range(n):
                now, old_input = np.float32(0), np.float32(0)
                for r in range(rank):
                    now = add(now, mul(k[r, coordinate], v[r, channel]))
                    old_input = add(old_input, mul(previous_k[r, coordinate], previous_v[r, channel]))
                updated = add(add(mul(a, state[channel, coordinate]), mul(b, old_input)), mul(g, now))
                assert np.isfinite(updated)
                next_state[channel, coordinate] = updated
                writes.append((word(updated) << 32) | word(updated))
                for r in range(rank):
                    y[r, channel] = add(y[r, channel], mul(updated, q[r, coordinate]))
        y = add(y, mul(d, v))
        outputs.extend(word(x) for x in y.T.ravel())
        high_state = float(a) * high_state + float(b) * (high_v.T @ high_k) + float(g) * (v.astype(np.float64).T @ hk)
        high_outputs.extend((hq @ high_state.T + float(d) * v.astype(np.float64)).T.ravel())
        state, previous_k, previous_v = next_state, k, v.copy()
        high_k, high_v = hk, v.astype(np.float64)
    base.hexes(stage / 'states.hex', writes, 16)
    base.hexes(stage / 'outputs.hex', outputs, 8)
    actual = np.asarray(outputs, dtype=np.uint32).view(np.float32).astype(np.float64)
    high = np.asarray(high_outputs)
    info['precision_metrics'] = []
    for name, sl in [('synthetic', slice(0, 32 * p * rank)), ('actual_checkpoint_trace', slice(32 * p * rank, None))]:
        error = actual[sl] - high[sl]
        info['precision_metrics'].append({
            'dataset': name, 'output_max_abs_error_vs_float64': float(np.abs(error).max()),
            'output_relative_rms_vs_float64': float(np.linalg.norm(error) / np.linalg.norm(high[sl])),
            'early_narrowing_max_output_change': 0.0,
        })
    info['trace_sha256'] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    return info
