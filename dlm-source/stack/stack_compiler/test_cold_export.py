"""Direct protocol export must preserve the legacy raw program exactly."""
from dataclasses import replace

import pytest

from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
from .kimi import _node, _read_raw, _write_raw
from .native_v3.native_api import Program, export_rtn


def legacy_export(schema, profile):
    root, specs, original = _read_raw(export_rtn(schema, profile=profile)[0])
    nodes = [dict(n, bytes={}) for n in original]
    for i, n in enumerate(original):
        if n['bytes']:
            mid = len(nodes)
            nodes.append(_node())
            nodes[i]['bytes'][0] = [(mid, 0)]
            nodes[mid]['bytes'] = n['bytes']
    start = len(nodes)
    nodes.extend([_node(), _node(), _node(), _node(True)])
    nodes[start]['calls'] = [(root, start + 1)]
    for source, byte, target in ((start+1, 1, start+2),
                                 (start+2, 0, start+3),
                                 (start+3, 1, start+2)):
        nodes[source]['bytes'][byte] = [(target, 0)]
    return _write_raw(start, specs, nodes)


@pytest.mark.parametrize('order', ['schema', 'any'])
@pytest.mark.parametrize('schema', [
    True, False, {'type':'string'}, {'type':'number'},
    {'enum':['汉字', 'line\nquote"', '', None, 3, True]},
    {'type':'array','items':{'type':'array','items':{'type':'boolean'}}},
    {'type':'object','properties':{'left':{'type':'string'},'right':{'type':'integer'}},
     'required':['right'],'additionalProperties':False},
    {'anyOf':[{'type':'string'},{'type':'array','items':{'type':'string'}}]},
])
def test_direct_json_envelope_matches_legacy(schema, order):
    profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order=order)
    before=legacy_export(schema,profile)
    after=export_rtn(schema,profile=profile,json_envelope=True)[0]
    assert after==before
    assert Program(after,raw=True).dump()==Program(before,raw=True).dump()
