"""Exact width and orientation certificate for one stored, bias-free SwiGLU layer.

The certificate concerns its ideal-real function on the full input space. For the
unsigned gate and quadratic invariants see Konda, arXiv:2612.02679, Prop. B.9(b).
No model forward, floating-point conversion, or reconstruction of derivatives is used.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

def bf16_mod3(words):
    """Map each finite little-endian BF16 dyadic to Z[1/2] → F₃, including subnormals."""
    words = np.asarray(words)
    if words.dtype != np.dtype('<u2'):
        raise ValueError('BF16 storage requires little-endian uint16 words')
    exponent = words >> 7 & 255
    if np.any(exponent == 255):
        raise ValueError('nonfinite BF16 coefficient')
    fraction = words & 127
    normal = exponent != 0
    significand = np.where(normal, 128 + fraction, fraction)
    negate = (words >> 15 != 0) ^ (~normal | (exponent & 1 != 0))
    residue = (significand % 3).astype(np.uint8)
    return np.where(negate, (3 - residue) % 3, residue)

def _gate_classes(gate):
    """Exact equality of BF16 rows up to sign, treating the two encodings of zero equally."""
    counts = {}
    zero_gate = 0
    for row in gate:
        magnitude = row & 32767
        active = np.flatnonzero(magnitude)
        if len(active) == 0:
            zero_gate += 1
            continue
        flip = row[active[0]] & 32768
        canonical = np.where(magnitude == 0, 0, row ^ flip).astype('<u2').tobytes()
        counts[canonical] = counts.get(canonical, 0) + 1
    return (len(counts), max(counts.values(), default=0), zero_gate)

class _TernaryBasis:
    """Echelon basis over F₃, with positive and negative entries packed into separate ints."""

    def __init__(self, width, *, low_first=False):
        self.width = width
        self.mask = (1 << width) - 1
        self.low_first = low_first
        self.rows = {}

    def insert(self, row, row_id):
        positive, negative = (int.from_bytes(np.packbits(row == r, bitorder='little').tobytes(), 'little') for r in (1, 2))
        while (live := (positive | negative)):
            pivot = (live & -live if self.low_first else live).bit_length() - 1
            value = 1 if positive & 1 << pivot else 2
            stored = self.rows.get(pivot)
            if stored is None:
                if value == 2:
                    positive, negative = (negative, positive)
                self.rows[pivot] = (positive, negative, self.mask ^ live, row_id, value)
                return
            bp, bn, bz, _, _ = stored
            if value == 1:
                bp, bn = (bn, bp)
            az = self.mask ^ live
            positive, negative = (positive & bz | az & bp | negative & bn, negative & bz | az & bn | positive & bp)

    def ordered_minor(self):
        rows = [self.rows[p] for p in sorted(self.rows)]
        return ([row[3] for row in rows], pow(2, sum((row[4] == 2 for row in rows)), 3))

def _permutation_sign_mod3(permutation):
    seen = set()
    cycles = 0
    for index in range(len(permutation)):
        if index in seen:
            continue
        cycles += 1
        while index not in seen:
            seen.add(index)
            index = permutation[index]
    return pow(2, len(permutation) - cycles, 3)

def _minor_det(gate, up, down, row_ids):
    """Replay the specified square minor with opposite pivot order and track row parity."""
    width = len(gate)
    if len(row_ids) != width or len(set(row_ids)) != width:
        raise ValueError('an ordered minor needs one distinct row per hidden unit')
    replay = _TernaryBasis(width, low_first=True)
    for position, row_id in enumerate(row_ids):
        k, o = divmod(row_id, len(down))
        if k < 0 or k >= gate.shape[1]:
            raise ValueError('minor row outside the tensor dimensions')
        replay.insert(down[o] * gate[:, k] * up[:, k] % 3, position)
    if len(replay.rows) != width:
        return 0
    order, triangular_det = replay.ordered_minor()
    return triangular_det * _permutation_sign_mod3(order) % 3

def certify(gate_words, up_words, down_words, *, max_probes=None):
    """Search coordinate probes until full rank or exhaustion. Deficiency is inconclusive."""
    gate, up, down = (bf16_mod3(x) for x in (gate_words, up_words, down_words))
    if gate.ndim != 2 or up.shape != gate.shape or down.ndim != 2 or (down.shape[1] != len(gate)):
        raise ValueError('expected gate/up[hidden,input], down[output,hidden]')
    width, inputs = gate.shape
    outputs = len(down)
    if min(width, inputs, outputs) < 1:
        raise ValueError('empty projection dimension')
    if max_probes is not None and max_probes < 0:
        raise ValueError('negative probe budget')
    classes, multiplicity, zero_gate = _gate_classes(gate_words)
    zero_up = int(np.count_nonzero(~np.any(up_words & 32767, axis=1)))
    zero_down = int(np.count_nonzero(~np.any(down_words & 32767, axis=0)))
    occupied_singletons = classes == width and zero_up == zero_down == 0
    basis = _TernaryBasis(width)
    ranks = []
    budget = inputs if max_probes is None else min(inputs, max_probes)
    for k in range(budget):
        scales = gate[:, k] * up[:, k] % 3
        block = down * scales % 3
        for o, row in enumerate(block):
            basis.insert(row, k * outputs + o)
            if len(basis.rows) == width:
                break
        ranks.append(len(basis.rows))
        if len(basis.rows) == width:
            break
    full_rank = len(basis.rows) == width
    result = dict(hidden_width=width, input_width=inputs, output_width=outputs, unsigned_nonzero_gate_classes=classes, max_gate_class_multiplicity=multiplicity, zero_gate_rows=zero_gate, zero_up_rows=zero_up, zero_down_columns=zero_down, coordinate_probes=list(range(len(ranks))), ranks_after_probe=ranks, rank_mod3=len(basis.rows), absolute_minimum_width=width if occupied_singletons else None, minimum_width_orientations_certified=occupied_singletons and full_rank)
    if full_rank:
        row_ids, determinant = basis.ordered_minor()
        replayed_det = _minor_det(gate, up, down, row_ids)
        if replayed_det != determinant:
            raise ArithmeticError('opposite-pivot determinant replay disagreed')
        result['minor'] = dict(prime=3, row_encoding='probe_coordinate * output_width + output_index', columns='all hidden neurons in checkpoint order', row_ids=row_ids, determinant_mod_prime=determinant, replay_determinant_mod_prime=replayed_det, integer_clearing_power_of_two=400)
    return result

def read_layer(model_path, layer):
    """Read only the safetensors header and three native BF16 payloads; hash their exact bytes."""
    tensors, identity = ({}, {})
    with Path(model_path).open('rb') as stream:
        byte_count, = struct.unpack('<Q', stream.read(8))
        if byte_count > 100000000:
            raise ValueError('oversized safetensors header')
        header = json.loads(stream.read(byte_count))
        prefix = f'model.layers.{layer}.mlp.'
        if any((name.startswith(prefix) and name.endswith('.bias') for name in header)):
            raise ValueError('expected a bias-free MLP')
        for projection in ('gate', 'up', 'down'):
            name = f'{prefix}{projection}_proj.weight'
            item = header[name]
            start, stop = item['data_offsets']
            shape = item['shape']
            if item['dtype'] != 'BF16' or len(shape) != 2 or min(shape) <= 0 or (start < 0) or (stop - start != 2 * math.prod(shape)):
                raise ValueError(f'invalid BF16 projection {name}')
            stream.seek(8 + byte_count + start)
            raw = stream.read(stop - start)
            if len(raw) != stop - start:
                raise ValueError(f'short payload for {name}')
            tensors[projection] = np.frombuffer(raw, dtype='<u2').reshape(shape)
            identity[name] = dict(shape=shape, dtype='BF16', sha256=hashlib.sha256(raw).hexdigest())
    return (tensors, identity)

def checkpoint_certificate(snapshot, layer=0):
    snapshot = Path(snapshot)
    config_raw = (snapshot / 'config.json').read_bytes()
    config = json.loads(config_raw)
    if config.get('model_type') != 'llama' or config.get('hidden_act') != 'silu' or config.get('mlp_bias', False):
        raise ValueError('expected a bias-free llama SwiGLU block')
    tensors, identity = read_layer(snapshot / 'model.safetensors', layer)
    if tensors['gate'].shape != (config['intermediate_size'], config['hidden_size']):
        raise ValueError('config and gate projection disagree')
    if tensors['down'].shape != tensors['gate'].T.shape:
        raise ValueError('config and down projection disagree')
    result = certify(tensors['gate'], tensors['up'], tensors['down'])
    cache = snapshot.parent.parent.name
    model_id = cache.removeprefix('models--').replace('--', '/') if cache.startswith('models--') else None
    return dict(schema='atlas.native-swiglu-rigidity.v1', model_id=model_id, snapshot_directory=snapshot.name, layer=layer, functional_domain='isolated bias-free SwiGLU layer on all real inputs', invariant='unsigned gate atoms and the vector-valued quadratic moment', config_sha256=hashlib.sha256(config_raw).hexdigest(), tensors=identity, certificate=result)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, help='Hugging Face snapshot containing model.safetensors')
    parser.add_argument('--layer', type=int, default=0)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--output', type=Path)
    target.add_argument('--verify', type=Path, help='regenerate the certificate and compare to this receipt')
    args = parser.parse_args()
    receipt = checkpoint_certificate(args.snapshot, args.layer)
    output = json.dumps(receipt, separators=(',', ':')) + '\n'
    if args.verify:
        recorded = json.loads(args.verify.read_text(encoding='utf-8'))
        for name in ('model_id', 'snapshot_directory'):
            recorded.pop(name, None)
            receipt.pop(name, None)
        if recorded != receipt:
            raise SystemExit('checkpoint or certificate differs from the receipt')
        print('Verified the projection hashes, structural checks, ranks and ordered minor.')
    elif args.output:
        args.output.write_text(output, encoding='utf-8')
    else:
        print(output, end='')
if __name__ == '__main__':
    main()
