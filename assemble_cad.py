"""Combine discipline models in a shared millimetre coordinate system."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np


def assemble(sources):
    result = dict(origin=[0, 0, 0], parts=[], skipped=0, omitted=0, duplicates=0)
    seen = {}
    for section, scene in sources:
        result['skipped'] += scene['skipped']
        result['omitted'] += scene['omitted']
        for part in scene['parts']:
            local = np.frombuffer(base64.b64decode(part['xyz']), '<f4').reshape(-1, 3)
            world = (local.astype('float64') + scene['origin']).astype('<f4')
            if not np.isfinite(world).all():
                raise ValueError(f'{section}: некорректные координаты')
            key = hashlib.sha256(world.tobytes() + base64.b64decode(part['faces'])).digest()
            if key in seen:
                seen[key].setdefault('also', []).append(dict(section=section, id=part['id'], layer=part['layer']))
                result['duplicates'] += 1
                continue
            result['parts'].append(dict(part, section=section,
                xyz=base64.b64encode(world.tobytes()).decode('ascii')))
            seen[key] = result['parts'][-1]
    if not result['parts']:
        raise ValueError('Нет геометрии для сборки')
    return result


def read_source(path):
    if path.suffix.lower() == '.scene':
        return json.loads(path.read_bytes())
    from drawing_cad import convert
    data, _ = convert(path.read_bytes(), lambda _: {})
    if 'cad' not in data:
        raise ValueError(f'{path}: нет объёмных объектов')
    return data['cad']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', metavar='SECTION=FILE')
    parser.add_argument('-o', type=Path, default=Path('drawings/Assembly.scene'))
    args = parser.parse_args()
    files = [entry.split('=', 1) for entry in args.sources]
    model = assemble((name, read_source(Path(path))) for name, path in files)
    print(len(model['parts']), 'объектов, точных повторов', model['duplicates'])
    args.o.write_text(json.dumps(model, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
