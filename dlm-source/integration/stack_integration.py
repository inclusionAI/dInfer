"""Install one compiler route without replacing the shared LLaDA controller."""

from integration.configuration import ConfigurationError, RuntimeChoice

_INSTALLED_CHOICE = None


def _install_stack_requests():
    from dconstrain._core.models.llada import compiler, serving

    from integration import lifetime_metrics, native_retirement
    from integration.stack_session import StackSession

    lifetime_metrics.install()
    native_retirement.install()
    original_request = compiler.CompiledToolGrammar.new_request
    original_fresh = serving.LLaDARequest.fresh

    def new_request(grammar):
        if not hasattr(grammar._program, "stack"):
            return original_request(grammar)
        return serving.LLaDARequest(
            StackSession(grammar._program, grammar._cache, profile=grammar._profile),
            grammar._profile,
            metadata=grammar._metadata,
            require_tool_call=True,
        )

    def fresh(request):
        if not isinstance(request._session, StackSession):
            return original_fresh(request)
        session = StackSession(request._session.program, request._session.cache, profile=request._profile)
        return type(request)(session, request._profile, metadata=request._metadata, require_tool_call=True)

    compiler.CompiledToolGrammar.new_request = new_request
    serving.LLaDARequest.fresh = fresh


def install():
    global _INSTALLED_CHOICE
    choice = RuntimeChoice.from_environment()
    if _INSTALLED_CHOICE is not None:
        if choice != _INSTALLED_CHOICE:
            raise ConfigurationError("compiler selection changed after installation")
        return
    from dconstrain._core.models.llada.compiler import ToolCompiler

    from integration.compiler_adapter import install as install_compiler

    if choice.compiler == "stack":
        _install_stack_requests()
    install_compiler(ToolCompiler, choice)
    _INSTALLED_CHOICE = choice
