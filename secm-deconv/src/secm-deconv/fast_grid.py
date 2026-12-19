"""Bounded-memory, deterministic threaded grid integration (float64).

All composition points and reference draws are evaluated. Only zero-count
categories are omitted from likelihoods (their contribution is exactly zero).
No posterior truncation beyond the historical block threshold is introduced.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import gammaln


def _ordered_map(function, count, workers):
    if workers == 1:
        yield from map(function, range(count))
    else:
        # Reduction order stays the same as serial execution; RNG is outside.
        with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
            yield from pool.map(function, range(count))


def grid_log_likelihood(counts, spikes, composition, maternal, embryo, unknown,
                        likelihood, effective_n, concentration, chunk_size, workers):
    prepared = []
    for sample, spike in zip(counts, spikes):
        active = sample > 0
        fractions = (1-spike)*composition
        fractions[:, 0] += spike
        scale = min(1., effective_n/sample.sum()) if effective_n is not None else 1.
        prepared.append((sample[active], fractions,
                         np.ascontiguousarray(maternal[:, active]),
                         np.ascontiguousarray(embryo[:, active]),
                         np.ascontiguousarray(unknown[:, active]) if unknown is not None else None,
                         scale))
    def one_draw(draw):
        answer = np.zeros(len(composition))
        for observed, fractions, m, e, u, scale in prepared:
            for first in range(0, len(composition), chunk_size):
                last = min(first+chunk_size, len(composition))
                f = fractions[first:last]
                q = f[:, 0, None]*m[draw] + f[:, 1, None]*e[draw]
                if u is not None:
                    q += f[:, 2, None]*u[draw]
                if likelihood == 'multinomial':
                    np.log(q, out=q)
                    q *= observed
                    answer[first:last] += scale*q.sum(axis=1)
                else:
                    q *= concentration
                    np.maximum(q, np.finfo(float).tiny, out=q)
                    answer[first:last] += (gammaln(q+observed)-gammaln(q)).sum(axis=1)
        return answer
    return np.asarray(list(_ordered_map(one_draw, len(maternal), workers)))


def grid_allocations(spikes, composition, joint_mass, maternal, embryo, unknown,
                     chunk_size, workers):
    shape = (len(spikes), maternal.shape[1])
    def one_draw(draw):
        result = np.zeros((4, *shape))
        for first in range(0, len(composition), chunk_size):
            last = min(first+chunk_size, len(composition))
            weights = joint_mass[draw, first:last]
            # Preserve the old block-skip rule exactly, then omit exact zeros.
            if weights.sum() < 1e-15:
                continue
            active = weights > 0
            weights = weights[active]
            base = composition[first:last][active]
            for sample_index, spike in enumerate(spikes):
                f = (1-spike)*base
                f[:, 0] += spike
                mp = f[:, 0, None]*maternal[draw]
                ep = f[:, 1, None]*embryo[draw]
                up = f[:, 2, None]*unknown[draw] if unknown is not None else None
                q = mp+ep
                if up is not None:
                    q += up
                # Predictive mean is linear in composition; no grid x feature product needed.
                average = np.sum(weights[:, None]*f, axis=0)
                result[3, sample_index] += average[0]*maternal[draw]+average[1]*embryo[draw]
                if up is not None:
                    result[3, sample_index] += average[2]*unknown[draw]
                # Divide source parts first: weight/q can overflow for tiny reference bins.
                mp /= q
                mp *= weights[:, None]
                ep /= q
                ep *= weights[:, None]
                result[0, sample_index] += mp.sum(axis=0)
                result[1, sample_index] += ep.sum(axis=0)
                if up is not None:
                    up /= q
                    up *= weights[:, None]
                    result[2, sample_index] += up.sum(axis=0)
        return result
    total = np.zeros((4, *shape))
    for partial in _ordered_map(one_draw, len(maternal), workers):
        total += partial
    return tuple(total)
