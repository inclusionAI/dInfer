"""Admit public XGrammar tokenizer fields only when DLM is actually used."""


def tokenizer_fields(tokenizer_info):
    """Return the original public values without loading a backend or patching AR.

    The distribution has a minimum XGrammar version, not an exact-version pin.
    Check the interface we use rather than guessing compatibility from a version
    string. Backend admission retains responsibility for values and token IDs.
    """
    import xgrammar

    tokenizer_type = getattr(xgrammar, "TokenizerInfo", None)
    if not isinstance(tokenizer_type, type):
        raise ImportError(
            "xgrammar.dlm requires XGrammar's public TokenizerInfo class. "
            "The installed XGrammar has not been modified."
        )
    if not isinstance(tokenizer_info, tokenizer_type):
        raise TypeError("tokenizer_info must be an xgrammar.TokenizerInfo")
    fields = {}
    for name in ("decoded_vocab", "vocab_size", "stop_token_ids", "special_token_ids"):
        try:
            fields[name] = getattr(tokenizer_info, name)
        except AttributeError as error:
            raise ImportError(
                f"xgrammar.dlm requires the public TokenizerInfo.{name} property; "
                "this XGrammar interface is incompatible with DLM. "
                "Its autoregressive APIs have not been modified."
            ) from error
    fields["source_info"] = tokenizer_info
    return fields
