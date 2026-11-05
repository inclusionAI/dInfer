"""Common schema checks, separate from execution and dataset semantic scoring."""


def schema_valid(case, generation):
    if generation.parse_error is not None:
        return False
    import jsonschema

    validator = jsonschema.validators.validator_for(case.schema)
    return validator(case.schema).is_valid(generation.value)


def scoring_failure(valid, error):
    """A failed evaluator supplies no semantic verdict; retain the schema check."""
    return dict(schema_valid=valid, semantic_correct=None, joint_correct=None, score_error=repr(error))
