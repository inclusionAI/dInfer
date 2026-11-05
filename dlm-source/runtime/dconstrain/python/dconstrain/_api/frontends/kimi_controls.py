"""Native Kimi control IDs and global call numbering, migrated from verified H4.

No process-global install hook, source digest, checkpoint path or model forward.
Each compiler passes its own start index and budget explicitly.
"""
from __future__ import annotations
import re
MARKERS = {'<|tool_calls_section_begin|>': 156901, '<|tool_calls_section_end|>': 156902, '<|tool_call_begin|>': 156903, '<|tool_call_argument_begin|>': 156904, '<|tool_call_end|>': 156905}

def sentinels():
    return {token: b'\x00KIMI' + bytes([65 + i]) + b'\x00' for i, token in enumerate(MARKERS.values())}

def ordinary_protocol_vocabulary(token_bytes):
    expected = {token: literal.encode() for literal, token in MARKERS.items()}
    if any((token_bytes.get(token) != piece for token, piece in expected.items())):
        return dict(token_bytes)
    return {token: piece for token, piece in token_bytes.items() if token not in expected and b'\x00' not in piece}

def counter_proof(max_new_tokens=2048, start_index=0):
    if type(max_new_tokens) is not int or max_new_tokens < 7:
        raise ValueError('output budget cannot fit one native call and section')
    if type(start_index) is not int or start_index < 0:
        raise ValueError('dialogue call offset must be a nonnegative integer')
    return dict(max_new_tokens=max_new_tokens, start_index=start_index, minimum_tokens_per_call=5, minimum_section_tokens=2, maximum_calls=(max_new_tokens - 2) // 5, proof='Native CALL_BEGIN, ARGUMENT_BEGIN and CALL_END each require one separate ID. Between them, the nonempty function/index header and JSON value each require at least one ordinary token. Native SECTION_BEGIN and SECTION_END require two more IDs. Controls cannot be merged into ordinary tokens; EOS is ignored in this conservative lower bound. Thus 5*calls+2<=output budget.', counter_representation='zero-field ChoiceSpec ID tags; shared decimal trie; no parameter-schema copies', resets='only at new dialogue start; never at function change or H32 boundary')

def _number_rule(builder, specs, start_index, maximum_calls):
    from dconstrain._core.grammars.json.actions import ChoiceOp
    rule = builder.rule()
    trie = {b'': rule.start}
    prefix_specs = {b'': list(specs[:-1])}
    for offset in range(maximum_calls):
        spelling = str(start_index + offset).encode('ascii')
        for length in range(1, len(spelling) + 1):
            prefix = spelling[:length]
            prefix_specs.setdefault(prefix, []).append(specs[offset])
            if prefix not in trie:
                trie[prefix] = builder.state()
                builder.byte(trie[prefix[:-1]], prefix[-1], trie[prefix])
        checked = builder.state()
        builder.choice(trie[spelling], checked, ChoiceOp('close', specs[offset]))
        builder.choice(checked, rule.accept, ChoiceOp('push', specs[offset + 1]))
    builder._kimi_counter_prefix_specs = {trie[prefix]: tuple(tags) for prefix, tags in prefix_specs.items()}
    return (rule, len(trie))

def compile_counter_tools(schema, profile, *, semantic_loss=False, max_new_tokens=2048, start_index=0, role_end_token_id=None):
    """Production RTN, with an environment guard on every number spelling."""
    if semantic_loss:
        raise ValueError('counter protocol is MAP-only pending semantic replay')
    from dconstrain._core.grammars.json.actions import ChoiceOp, ChoiceSpec
    from dconstrain._core.grammars.json.rtn_builder import _RTNBuilder
    from dconstrain._api.frontends.call_envelope import tool_branches
    from dconstrain._api.frontends.membership import LIMIT, compile_rtn, membership_pda, prepare_call_schemas
    proof = counter_proof(max_new_tokens, start_index)
    outer, parameters = prepare_call_schemas(schema, profile)
    if outer.get('minItems', 0) != 1 or 'maxItems' in outer:
        raise ValueError('native required-tool transport requires minItems=1 and no maxItems')
    branches = tool_branches(outer)
    names_by_branch = [branch['properties']['name'].get('enum', [branch['properties']['name'].get('const')]) for branch in branches]
    names = tuple((name for group in names_by_branch for name in group))
    if not names or any((not isinstance(name, str) or re.fullmatch('[A-Za-z0-9_.-]+', name) is None for name in names)) or len(set(names)) != len(names):
        raise ValueError('native function names must be unique nonempty [A-Za-z0-9_.-]+')
    builder = _RTNBuilder(max_states=LIMIT, max_literal_bytes=LIMIT)
    root = builder.rule()
    maximum = proof['maximum_calls']
    specs = tuple((builder.choice_spec(ChoiceSpec(0, 0)) for _ in range(maximum + 1)))
    number, trie_states = _number_rule(builder, specs, start_index, maximum)
    call_start, after_call, end_section, after_section, pushed = (builder.state() for _ in range(5))
    symbols = sentinels()
    if role_end_token_id is not None:
        if type(role_end_token_id) is not int or role_end_token_id < 0 or role_end_token_id in symbols:
            raise ValueError('role-end must have a distinct nonnegative physical ID')
        symbols[role_end_token_id] = b'\x00KIMIROLEEND\x00'
    symbol = lambda spelling: symbols[MARKERS[spelling]]
    builder.literal(root.start, symbol('<|tool_calls_section_begin|>'), pushed)
    builder.choice(pushed, call_start, ChoiceOp('push', specs[0]))
    builder.eps(after_call, call_start)
    for spec in specs[1:]:
        builder.choice(after_call, end_section, ChoiceOp('close', spec))
    builder.literal(end_section, symbol('<|tool_calls_section_end|>'), after_section)
    builder.eps(after_section, root.accept)
    if role_end_token_id is not None:
        builder.literal(after_section, symbols[role_end_token_id], root.accept)
    for document, branch_names in zip(parameters, names_by_branch, strict=True):
        _, parameter_rule = compile_rtn(document, profile, builder=builder)
        for name in branch_names:
            name_start, index_start, index_done, args_start, args_end = (builder.state() for _ in range(5))
            builder.literal(call_start, symbol('<|tool_call_begin|>') + b'functions.', name_start)
            builder.literal(name_start, (name + ':').encode(), index_start)
            builder.call(index_start, number, index_done)
            builder.literal(index_done, symbol('<|tool_call_argument_begin|>'), args_start)
            for byte in b' \t\r\n':
                builder.byte(args_start, byte, args_start)
                builder.byte(args_end, byte, args_end)
            builder.call(args_start, parameter_rule, args_end)
            builder.literal(args_end, symbol('<|tool_call_end|>'), after_call)
    parser = membership_pda(builder, root, max_epsilon_threads=LIMIT, semantic_loss=False)
    parser._native_tool_names = names
    parser._kimi_atomic_control_sentinels = symbols
    parser._kimi_counter_proof = proof
    parser._kimi_counter_spec_ids = specs
    parser._kimi_counter_prefix_specs = builder._kimi_counter_prefix_specs
    parser._kimi_counter_rtn_stats = dict(total_rtn_states=len(builder.byte_edges), counter_tags=len(specs), number_trie_states=trie_states, number_rules=1, parameter_documents=len(parameters), functions=len(names))
    return parser
