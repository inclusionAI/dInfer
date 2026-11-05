"""Compiler-local H4 coordinates; no replacement of generic schema classes."""

from .coordinates import AtomicSchemaCoordinates


class AtomicCounterCoordinates(AtomicSchemaCoordinates):
    def __init__(self, schema):
        super().__init__(schema, getattr(schema.parser, "_kimi_atomic_control_sentinels", {}))
        self._counter_prefix_specs = getattr(schema.parser, "_kimi_counter_prefix_specs", {})
        self._counter_prefix_program_cache = {}

    def counter_prefix_programs(self, state):
        if state == self.padding or not self._counter_prefix_specs:
            return None
        known = self._counter_prefix_program_cache.get(state)
        if known is not None:
            return known
        pairs = self.schema.states.pairs(self.unwrap(state))
        if not any((atom.pc in self._counter_prefix_specs for atom, _stack in pairs)):
            return None
        from dconstrain._core.grammars.json.actions import ChoiceOp

        programs = set()
        for atom, stack in pairs:
            if not self.schema._static_productive(atom, stack):
                continue
            tags = self._counter_prefix_specs.get(atom.pc)
            if tags is None:
                programs.add(self.schema._choice_program(atom.pending_choice_ops))
            else:
                for tag in tags:
                    programs.add(
                        self.schema._choice_program(atom.pending_choice_ops + (ChoiceOp("close", tag),))
                    )
        result = tuple(sorted(programs, key=lambda program: program.ops))
        self._counter_prefix_program_cache[state] = result
        return result

    def counter_prefix_effect(self, state):
        from dconstrain._core.compiler.symbolic.coordinates import ChoiceEffectProgram

        programs = self.counter_prefix_programs(state)
        return ChoiceEffectProgram.guard_any(programs) if programs else None

    def is_productive(self, state, environment_id):
        programs = self.counter_prefix_programs(state)
        if programs is None:
            return super().is_productive(state, environment_id)
        return any((program.is_applicable(self.choice_environments, environment_id) for program in programs))

    def productivity_effect(self, state):
        if self.counter_prefix_programs(state) is None:
            return super().productivity_effect(state)
        return self.counter_prefix_effect(state)

    def counter_completion_programs(self, state):
        if not self._symbols or state == self.padding:
            return ()
        programs = {
            self.schema._choice_program(atom.pending_choice_ops)
            for atom in self.schema.local_core(self.unwrap(state)).atoms
            if atom.pc == self.schema._complete_pc
        }
        return tuple(sorted(programs, key=lambda program: program.ops))
