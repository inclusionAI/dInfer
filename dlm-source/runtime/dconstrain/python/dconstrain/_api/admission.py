"""Memory-asset admission; no compile, disk access or decoder self-test."""

def snapshot_empty_evidence(snapshot, initial_coordinate):
    geometry = tuple((int(value) for value in snapshot.runtime_geometry()))
    if geometry[1] != 0:
        return None
    core, continuation, environment = map(int, initial_coordinate)
    row = int(snapshot.state_row_index(core, continuation))
    flags = int(snapshot.core_flags(core))
    if flags & 4:
        return None
    productivity = int(snapshot.graph_views()[3][row])
    if productivity != 0:
        return None
    return {'reason': 'compiled_language_empty', 'proof': 'zero transitions and non-accepting, non-productive initial state', 'row_count': geometry[0], 'transition_count': geometry[1], 'initial_coordinate': [core, continuation, environment], 'initial_row': row, 'initial_core_flags': flags, 'initial_productivity_mode': productivity, 'source': 'verified immutable native snapshot; no schema rewrite', 'model_request_started': False}
