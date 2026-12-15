"""Inspect candidate nodes in an ML Drift WebGPU program cache, offline.

The schemas are CacheMetadata, InferenceContext and GpuModel from the locally
available LiteRT/ML Drift source. Results are static cache records, not proof
that a particular trace job executed a particular node.
"""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct

from flatbuffers.number_types import Int32Flags, Int64Flags, Uint64Flags
from flatbuffers.table import Table


def field(table, index):
    return table.Offset(4 + index * 2)


def scalar(table, index, typ):
    offset = field(table, index)
    return table.Get(typ, table.Pos + offset) if offset else 0


def text_field(table, index):
    offset = field(table, index)
    return table.String(table.Pos + offset).decode('utf-8', errors='replace') if offset else None


def table_field(table, index):
    offset = field(table, index)
    return Table(table.Bytes, table.Indirect(table.Pos + offset)) if offset else None


def vector(table, index, typ):
    offset = field(table, index)
    if not offset:
        return []
    begin = table.Vector(offset)
    return [table.Get(typ, begin + i * typ.bytewidth) for i in range(table.VectorLen(offset))]


def tables(table, index):
    offset = field(table, index)
    if not offset:
        return []
    begin = table.Vector(offset)
    return [Table(table.Bytes, table.Indirect(begin + i * 4)) for i in range(table.VectorLen(offset))]


def vector3(table):
    return [scalar(table, i, Int32Flags) for i in range(3)] if table else None


def tensor_records(gpu_model):
    records = {}
    for index in (1, 2):
        for record in tables(gpu_model, index):
            desc = table_field(record, 0)
            if not desc:
                continue
            shape = table_field(desc, 4)
            ident = scalar(record, 1, Int32Flags)
            records[ident] = {'id': ident,
                'shape_bhwdc': [scalar(shape, i, Int32Flags) for i in range(5)] if shape else None,
                'stored_in_const_tensors': index == 2}
    return records


def inspect_cache(data, terms):
    root = Table(data, struct.unpack_from('<I', data, 0)[0])
    results = []
    for entry in tables(root, 0):
        start, size = scalar(entry, 1, Uint64Flags), scalar(entry, 2, Uint64Flags)
        if size < 4 or start + size > len(data):
            raise ValueError('Cache entry is outside the file')
        ctx = Table(data, start + struct.unpack_from('<I', data, start)[0])
        programs = tables(ctx, 2)
        matches = {}
        for program in programs:
            source = text_field(program, 0)
            if source and all(term in source for term in terms):
                matches[scalar(program, 1, Uint64Flags)] = source
        if not matches:
            continue
        gpu_model = table_field(ctx, 0)
        nodes = tables(gpu_model, 0)
        fingerprints = vector(ctx, 3, Uint64Flags)
        groups = tables(ctx, 1)
        if len(nodes) != len(fingerprints) or len(nodes) != len(groups):
            raise ValueError('Cache node, fingerprint and workgroup counts differ')
        tensors = tensor_records(gpu_model)
        refs = {}
        for ids_index, refs_index, kind in ((3, 5, 'input'), (4, 6, 'output')):
            ids = vector(gpu_model, ids_index, Int32Flags)
            values = vector(gpu_model, refs_index, Int64Flags)
            if len(ids) != len(values):
                raise ValueError('Cache tensor IDs and references have different lengths')
            for tensor_id, ref in zip(ids, values):
                refs.setdefault(tensor_id, []).append({'kind': kind, 'ref': ref})
        for index, fingerprint in enumerate(fingerprints):
            if fingerprint not in matches:
                continue
            node = nodes[index]
            op = table_field(node, 0)
            ids_in = vector(node, 1, Int32Flags)
            ids_out = vector(node, 2, Int32Flags)
            source = matches[fingerprint]
            results.append({'cache_entry_key': scalar(entry, 0, Uint64Flags),
                'platform': text_field(ctx, 4), 'node_index': index, 'node_name': text_field(node, 3),
                'fingerprint': fingerprint, 'wgsl_sha256': hashlib.sha256(source.encode()).hexdigest(),
                'cached_workgroup_size': vector3(groups[index]),
                'cached_grid_size': vector3(table_field(op, 9)) if op else None,
                'cached_group_count_raw': vector3(table_field(op, 12)) if op else None,
                'inputs': [{**tensors.get(i, {'id': i, 'shape_bhwdc': None}),
                            'model_refs': refs.get(i, [])} for i in ids_in],
                'outputs': [{**tensors.get(i, {'id': i, 'shape_bhwdc': None}),
                             'model_refs': refs.get(i, [])} for i in ids_out]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--term', required=True, action='append')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.cache.resolve() == args.out.resolve():
        parser.error('output must not overwrite cache')
    with args.cache.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            rows = inspect_cache(data, args.term)
        finally:
            data.close()
    args.out.write_text(json.dumps({'cache_sha256': digest, 'terms': args.term, 'nodes': rows,
        'scope': 'static cached GPU nodes; no verified link to a trace job or LiteRT graph node',
        'limitations': ['Cached grid and workgroup fields are not a measurement of an executed dispatch.',
                        'A zero cached group count can be an uninitialized value, not an executed dispatch.']}, indent=2) + '\n')
    print(f'Wrote {len(rows)} cached candidate nodes to {args.out}; trace linkage remains unconfirmed')


if __name__ == '__main__':
    main()
