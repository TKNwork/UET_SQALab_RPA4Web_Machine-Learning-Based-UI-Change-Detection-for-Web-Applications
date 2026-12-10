"""Rebuild the assignment matrix from the archived Britannica cost trace."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def audit(inference, endpoint):
    info = inference['evidence_detail']['cost_matrix_info']
    trace = info['candidate_trace']
    before, after = ({value: i for i, value in enumerate(dict.fromkeys(row[key] for row in trace))}
                     for key in ('before_id', 'after_id'))
    m, n = len(before), len(after)
    if len(trace) != m * n or (m, n) != (info['n_before'], info['n_after']):
        raise ValueError('Incomplete pairwise cost trace')
    unmatched = inference['config']['unmatched_cost']
    limit = min(unmatched, inference['config']['max_match_cost'])
    prohibited = 1e9
    matrix = np.full((m + n, m + n), prohibited)
    matrix[m:, n:] = 0
    matrix[np.arange(m), n + np.arange(m)] = unmatched / 2
    matrix[m + np.arange(n), np.arange(n)] = unmatched / 2
    seen = set()
    for row in trace:
        edge = before[row['before_id']], after[row['after_id']]
        if edge in seen:
            raise ValueError('Duplicate trace edge')
        seen.add(edge)
        detail = row['evidence']
        cost = sum(detail['components'].values()) if detail is not None else None
        if detail is not None and not isclose(cost, detail['cost'], abs_tol=1e-10):
            raise ValueError('Trace cost differs from the sum of evidence terms')
        allowed = cost is not None and cost <= limit
        if allowed != row['feasible']:
            raise ValueError('Trace differs from the cost cutoff')
        if allowed:
            matrix[edge] = cost

    match = next(row for row in inference['matched_pairs'] if row['before_id'] == endpoint)
    edge = before[endpoint], after[match['after_id']]
    rows, cols = linear_sum_assignment(matrix)
    if edge not in set(zip(rows, cols)):
        raise ValueError('The recorded button edge is absent from the reconstructed optimum')
    optimum, cost = float(matrix[rows, cols].sum()), float(matrix[edge])
    matrix[edge] = prohibited
    rows, cols = linear_sum_assignment(matrix)
    banned = float(matrix[rows, cols].sum())
    if not isclose(optimum, info['optimum_assignment_cost'], abs_tol=1e-10):
        raise ValueError('Reconstructed optimum differs from the trace')
    if round(banned - optimum, 4) != match['evidence']['cost_gap_ban']:
        raise ValueError('Reconstructed stability gap differs from the trace')
    return {'m': m, 'n': n, 'lambda': unmatched, 'before_id': endpoint, 'after_id': match['after_id'],
            'cost': cost, 'terms': match['evidence']['components'], 'optimum': optimum,
            'optimum_without_edge': banned, 'delta': banned - optimum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    data = json.loads(raw)
    if data['pair'] != '031_britannica_com':
        parser.error('Expected the archived Britannica 031 example')
    result = {'pair': data['pair'], 'trace_sha256': sha256(raw).hexdigest(), 'trace_revision': data['git_commit'],
              'configurations': {mode: audit(data['runs'][mode]['inference'], 'fused_33')
                                 for mode in ('full', 'no_anchor')}}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
