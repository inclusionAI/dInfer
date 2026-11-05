"""Exact, bounded lowering of finite object applicators into existing RTN rules.

Only required Boolean discriminators and object-union sibling conjunctions are
handled. Unproved combinations keep their original capability rejection. Local
references are left untouched because moving schema nodes could change pointers.
"""
from copy import deepcopy

from .normalization import (
    _NON_ASSERTION_KEYWORDS, _SINGLE_SUBSCHEMA_KEYWORDS,
    _SUBSCHEMA_ARRAY_KEYWORDS, _SUBSCHEMA_MAP_KEYWORDS, _json_values_equal,
)


class _Unsupported(Exception):
    pass


_OBJECT = {'type', 'properties', 'required', 'additionalProperties',
           'minProperties', 'maxProperties'}
_LEAF = {'type', 'const', 'enum', 'minLength', 'maxLength', 'minimum', 'maximum',
         'exclusiveMinimum', 'exclusiveMaximum', 'pattern', 'format', 'multipleOf'}
_LOWER = {'minLength', 'minimum', 'exclusiveMinimum', 'minProperties'}
_UPPER = {'maxLength', 'maximum', 'exclusiveMaximum', 'maxProperties'}


def _leaf(left, right):
    if left is False or right is False:
        return False
    if left is True:
        return deepcopy(right)
    if right is True:
        return deepcopy(left)
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise _Unsupported
    if (set(left) | set(right)) - _LEAF - _NON_ASSERTION_KEYWORDS:
        raise _Unsupported
    result = deepcopy(left)
    for key, value in right.items():
        if key not in result or key in _NON_ASSERTION_KEYWORDS:
            result[key] = deepcopy(value)
        elif _json_values_equal(result[key], value):
            continue
        elif key in {'exclusiveMinimum', 'exclusiveMaximum'} and (type(result[key]) is bool or type(value) is bool):
            raise _Unsupported
        elif key in _LOWER:
            result[key] = max(result[key], value)
        elif key in _UPPER:
            result[key] = min(result[key], value)
        elif key == 'type' and isinstance(result[key], str) and isinstance(value, str):
            if {result[key], value} == {'integer', 'number'}:
                result[key] = 'integer'
            else:
                return False
        elif key == 'const':
            return False
        elif key == 'enum' and isinstance(result[key], list) and isinstance(value, list):
            result[key] = [x for x in result[key] if any(_json_values_equal(x, y) for y in value)]
            if not result[key]:
                return False
        else:
            raise _Unsupported
    return result


def _object(left, right):
    if right is False or left is False:
        return False
    if right is True:
        return deepcopy(left)
    if not isinstance(right, dict) or not isinstance(left, dict):
        raise _Unsupported
    if (set(left) | set(right)) - _OBJECT - _NON_ASSERTION_KEYWORDS:
        raise _Unsupported
    if left.get('type') != 'object' or right.get('type', 'object') != 'object':
        raise _Unsupported
    la, ra = left.get('additionalProperties', True), right.get('additionalProperties', True)
    if type(la) is not bool or type(ra) is not bool:
        raise _Unsupported
    lp, rp = left.get('properties', {}), right.get('properties', {})
    if not isinstance(lp, dict) or not isinstance(rp, dict):
        raise _Unsupported
    order = list(dict.fromkeys([*lp, *rp]))
    names = [k for k in order if (la or k in lp) and (ra or k in rp)]
    required = list(dict.fromkeys([*left.get('required', []), *right.get('required', [])]))
    closed = not la or not ra
    if closed and any(k not in names for k in required):
        return False
    props = {k: _leaf(lp.get(k, True), rp.get(k, True)) for k in names}
    if any(props.get(k) is False for k in required):
        return False
    result = {k: deepcopy(v) for k, v in left.items() if k in _NON_ASSERTION_KEYWORDS}
    result.update(type='object', properties=props, required=required)
    if closed or 'additionalProperties' in left or 'additionalProperties' in right:
        result['additionalProperties'] = not closed
    for key in ('minProperties', 'maxProperties'):
        values = [x[key] for x in (left, right) if key in x]
        if values:
            result[key] = (max if key == 'minProperties' else min)(values)
    return result


def _disjoint_objects(branches):
    for index, left in enumerate(branches):
        for right in branches[index + 1:]:
            if left is False or right is False:
                continue
            proved = False
            for field in set(left.get('required', ())) & set(right.get('required', ())):
                a = left.get('properties', {}).get(field, True)
                b = right.get('properties', {}).get(field, True)
                if not isinstance(a, dict) or not isinstance(b, dict):
                    continue
                av = [a['const']] if 'const' in a else a.get('enum')
                bv = [b['const']] if 'const' in b else b.get('enum')
                if (isinstance(av, list) and isinstance(bv, list)
                        and not any(_json_values_equal(x, y) for x in av for y in bv)):
                    proved = True
                    break
            if not proved:
                return False
    return True


def _has_reference(schema):
    if isinstance(schema, dict):
        if any(k in schema for k in ('$ref', '$dynamicRef', '$recursiveRef')):
            return True
        return any(_has_reference(v) for v in schema.values())
    return isinstance(schema, list) and any(_has_reference(v) for v in schema)


def lower_object_applicators(schema, *, dialect='2020-12'):
    """Return (owned schema, proof descriptions); never silently widen constraints."""
    document = deepcopy(schema)
    if _has_reference(document):
        return document, ()
    events = []

    def visit(node, path):
        if not isinstance(node, dict):
            return node
        result = dict(node)
        # Only schema-valued keywords are traversed; const/default/example data
        # can contain arbitrary dictionaries spelling schema keywords.
        for key in _SINGLE_SUBSCHEMA_KEYWORDS:
            if key in result and isinstance(result[key], (dict, bool)):
                result[key] = visit(result[key], path + '/' + key)
        for key in _SUBSCHEMA_ARRAY_KEYWORDS:
            if isinstance(result.get(key), list):
                result[key] = [visit(x, path + '/' + key + '/' + str(i)) for i, x in enumerate(result[key])]
        for key in _SUBSCHEMA_MAP_KEYWORDS:
            if isinstance(result.get(key), dict):
                result[key] = {k: visit(v, path + '/' + key + '/' + k) for k, v in result[key].items()}
        if result.get('type') != 'object':
            return result
        annotations = {k: deepcopy(v) for k, v in result.items() if k in _NON_ASSERTION_KEYWORDS}
        try:
            if 'if' in result and dialect in {'07', '2019-09', '2020-12'}:
                condition = result['if']
                if not isinstance(condition, dict) or set(condition) - {'properties', 'required'}:
                    return result
                tests = condition.get('properties', {})
                if not isinstance(tests, dict) or len(tests) != 1:
                    return result
                field, predicate = next(iter(tests.items()))
                if (not isinstance(predicate, dict) or set(predicate) != {'const'}
                        or type(predicate['const']) is not bool
                        or set(condition.get('required', [])) - {field}
                        or field not in result.get('required', [])
                        or result.get('properties', {}).get(field, {}).get('type') != 'boolean'):
                    return result
                base = {k: v for k, v in result.items() if k not in {'if', 'then', 'else'}}
                branches = []
                for truth in (True, False):
                    extra = result.get('then' if truth == predicate['const'] else 'else', True)
                    branch = _object(base, extra)
                    if branch is not False:
                        branch['properties'][field] = _leaf(branch['properties'][field], {'const': truth})
                        if branch['properties'][field] is False:
                            branch = False
                    branches.append(branch)
                annotations['anyOf'] = branches
                events.append(dict(path=path, kind='required_boolean_if_then_else', exact=True, discriminator=field))
                return annotations
            union = 'oneOf' if 'oneOf' in result else 'anyOf' if 'anyOf' in result else None
            if union and (set(result) - _NON_ASSERTION_KEYWORDS - {union, 'type'}):
                alternatives = result[union]
                if not isinstance(alternatives, list) or not 1 <= len(alternatives) <= 32:
                    return result
                base = {k: v for k, v in result.items() if k != union}
                branches = [_object(base, branch) for branch in alternatives]
                if union == 'oneOf' and not _disjoint_objects(branches):
                    return result
                emitted = 'anyOf' if union == 'oneOf' else union
                annotations[emitted] = branches
                events.append(dict(path=path, kind='object_union_sibling_conjunction', exact=True,
                                   union=union, emitted_union=emitted,
                                   finite_discriminator_proof=union == 'oneOf',
                                   root_additional_properties_preserved=True))
                return annotations
        except (_Unsupported, TypeError, ValueError, AttributeError):
            # Existing capability admission still sees the original assertions.
            return result
        return result

    lowered = visit(document, '$')
    return lowered, tuple(events)
