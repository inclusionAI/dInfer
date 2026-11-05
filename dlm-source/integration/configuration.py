"""One compiler/protocol contract, checked before loading Torch or a model."""

import hashlib
import importlib.metadata
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from constrain_platform.datasets.configuration import dataset_spec
from llada_runtime.policy import COMMIT_POLICIES, CONFIDENCE_POLICIES, POLICIES, experiment_strategies

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/fast_dingo.json"
PROTOCOL = "kimi-counter"
VARIANTS = tuple(POLICIES)
CONTROLLED_PREFIXES = ("DCONSTRAIN_", "FA_DECODE_", "STACK_", "NS_NATIVE_", "DLM_", "DLLM_", "XGRAMMAR_DLM_")
LIBRARIES = {
    "commit_policy": ("DCONSTRAIN_COMMIT_POLICY_EXTENSION",),
    "packed_rows": ("DCONSTRAIN_SNAPSHOT_EXTENSION", "FA_DECODE_PACKED_ROWS_EXTENSION"),
    "choice_frontier": ("FA_DECODE_CHOICE_FRONTIER_EXTENSION",),
    "local_effect": ("FA_DECODE_LOCAL_EFFECT_EXTENSION",),
    "shortrow": ("DCONSTRAIN_SHORTROW_EXTENSION", "DCONSTRAIN_STRATEGY_EXTENSION"),
    "legacy_fp32": ("DCONSTRAIN_LLADA_LEGACY_FP32_EXTENSION",),
    "weighted_transfer": ("DCONSTRAIN_WEIGHTED_TRANSFER_EXTENSION", "FA_DECODE_COOPERATIVE_BETA_EXTENSION"),
    "indel": ("DCONSTRAIN_INDEL_EXTENSION",),
    "handoff": ("DCONSTRAIN_HANDOFF_EXTENSION",),
    "prepare": ("DCONSTRAIN_PREPARE_EXTENSION",),
    "stack_native": ("NS_NATIVE_LIBRARY",),
    "stack_bridge": ("DCONSTRAIN_STACK_BRIDGE_EXTENSION",),
}


class ConfigurationError(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def software_versions():
    versions = {"python": sys.version}
    for name in ("torch", "xgrammar", "transformers", "sglang", "requests", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


@dataclass(frozen=True)
class RuntimeChoice:
    compiler: str
    property_order: str
    profile: str = "fast-dingo"
    protocol: str = PROTOCOL
    commit_policy: str = "original"
    confidence: str = "local"

    def __post_init__(self):
        if self.confidence not in {*CONFIDENCE_POLICIES, "compare"}:
            raise ConfigurationError("confidence must be local, global or compare")
        if self.commit_policy not in {*COMMIT_POLICIES, "compare"}:
            raise ConfigurationError("commit_policy must be original, refresh or compare")
        if self.compiler not in ("default", "stack"):
            raise ConfigurationError("compiler must be default or stack; old aliases are removed")
        if self.property_order not in ("schema", "any"):
            raise ConfigurationError("property_order must be schema or any")
        if self.profile != "fast-dingo" or self.protocol != PROTOCOL:
            raise ConfigurationError(
                "this integration requires Fast DINGO and the strict Kimi counter protocol"
            )

    @classmethod
    def from_environment(cls, env=None):
        env = os.environ if env is None else env
        retired = [
            k
            for k in ("DCONSTRAIN_COLD_METHOD", "STACK_ORDER", "DCONSTRAIN_LOCAL_EFFECT_EXTENSION")
            if k in env
        ]
        if retired:
            raise ConfigurationError(
                "retired wiring: "
                + ", ".join(retired)
                + "; use --compiler default|stack and --order schema|any"
            )
        try:
            choice = cls(
                env["DCONSTRAIN_COMPILER"],
                env["DCONSTRAIN_PROPERTY_ORDER"],
                env["DCONSTRAIN_PROFILE"],
                env["DCONSTRAIN_PROTOCOL"],
                env.get("DCONSTRAIN_COMMIT_POLICY", "original"),
                env.get("DCONSTRAIN_CONFIDENCE", "local"),
            )
        except KeyError as error:
            raise ConfigurationError("missing runtime contract; use python -m integration.launch") from error
        if "FA_DECODE_PROPERTY_ORDER" in env and env["FA_DECODE_PROPERTY_ORDER"] != choice.property_order:
            raise ConfigurationError("conflicting property-order settings")
        expected_rows = "1" if choice.compiler == "stack" else "0"
        if "STACK_FACTORED_ENV_ROWS" in env and env["STACK_FACTORED_ENV_ROWS"] != expected_rows:
            raise ConfigurationError(
                "retired stack algorithm switch; the stack method always uses templates/on-demand env/cold head"
            )
        return choice

    def environment(self):
        profile = json.loads(PROFILE.read_text())
        if profile["name"] != self.profile or profile["protocol"] != self.protocol:
            raise ConfigurationError("profile manifest identity mismatch")
        env = dict(profile["environment"])
        env.update(
            DCONSTRAIN_COMPILER=self.compiler,
            DCONSTRAIN_PROPERTY_ORDER=self.property_order,
            DCONSTRAIN_PROFILE=self.profile,
            DCONSTRAIN_PROTOCOL=self.protocol,
            DCONSTRAIN_COMMIT_POLICY=self.commit_policy,
            DCONSTRAIN_CONFIDENCE=self.confidence,
            DCONSTRAIN_POSTERIOR_SKIP_MODEL_NORM="1",
            FA_DECODE_PROPERTY_ORDER=self.property_order,
            STACK_MAX_NEW_TOKENS="256",
            STACK_FACTORED_ENV_ROWS="1" if self.compiler == "stack" else "0",
            FA_DECODE_PLANNER_CPU_THREADS="4",
            DLM_EXECUTION_MODE="legacy",
            DLLM_DECODE_BACKEND="fused",
            FA_DECODE_COOPERATIVE_BETA_JIT="0",
            FA_DECODE_COOPERATIVE_BETA_JIT_REQUIRED="0",
        )
        # configure_environment() uses these same values in spawned TP ranks.
        env.update(
            FA_DECODE_COMPILE_WORKERS="4",
            FA_DECODE_SERVER_CACHE_REGIME="normal",
            FA_DECODE_COOPERATIVE_BOOLEAN="1",
            FA_DECODE_RUNTIME_LAYOUT_PREWARM="1",
            FA_DECODE_RUNTIME_DEVICE_PREWARM="1",
            FA_DECODE_RUNTIME_ASYNC_SLAB_BIND="1",
            FA_DECODE_RUNTIME_ASYNC_SLAB_BYTES="16777216",
            FA_DECODE_NATIVE_PLANNER_RELEASE_MODE="graph",
            DCONSTRAIN_LLADA_MAX_DEPTH="4",
            DCONSTRAIN_LLADA_GENERIC_DEPTH="4",
        )
        return env


def check_parent_environment(env):
    inherited = sorted(k for k in env if k.startswith(CONTROLLED_PREFIXES))
    if inherited:
        raise ConfigurationError(
            "ambient runtime overrides are not accepted: "
            + ", ".join(inherited)
            + "; configure the run through the launcher/deployment file"
        )


def check_name(name):
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name)
        or ".." in name
    ):
        raise ConfigurationError("run name must be a simple new directory name")


def read_deployment(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    required = {
        "checkpoint",
        "sglang_python",
        "inputs",
        "devices",
        "libraries",
    }
    specification = dataset_spec(value)
    if specification["kind"] == "bfcl":
        required |= {"bfcl_support", "corpus"}
    if not required <= value.keys() or set(value) - required - {"dataset", "namespace"}:
        raise ConfigurationError(
            "deployment fields must be: " + ", ".join(sorted(required)) + "; optional dataset, namespace"
        )
    namespace = value.get("namespace")
    if namespace is not None and (
        not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", namespace)
    ):
        raise ConfigurationError("namespace must be a plain resource identifier")
    devices = value["devices"]
    if (
        not isinstance(devices, list)
        or len(devices) != 4
        or any(type(d) is not int or d < 0 for d in devices)
        or len(set(devices)) != 4
    ):
        raise ConfigurationError("the validated TP4 profile requires four distinct nonnegative GPU IDs")
    if not isinstance(value["libraries"], dict) or set(value["libraries"]) - LIBRARIES.keys():
        raise ConfigurationError("unknown native library name")

    def resolve(value):
        candidate = Path(value).expanduser()
        return str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())

    for key in ("checkpoint", "sglang_python", "bfcl_support", "inputs", "corpus"):
        if key in value:
            value[key] = resolve(value[key])
    value["libraries"] = {k: resolve(v) for k, v in value["libraries"].items()}
    return value


def validate_deployment(deployment, choice):
    needed = set(LIBRARIES) - ({"stack_native", "stack_bridge"} if choice.compiler == "default" else set())
    if choice.commit_policy == "original":
        needed.discard("commit_policy")
    missing = sorted(needed - deployment["libraries"].keys())
    if missing:
        raise ConfigurationError("missing native libraries: " + ", ".join(missing))
    specification = dataset_spec(deployment)
    paths = [deployment["inputs"]]
    paths += [
        str(Path(deployment["checkpoint"]) / "tokenizer.json"),
        str(Path(deployment["checkpoint"]) / "config.json"),
        str(Path(deployment["sglang_python"]) / "sglang/__init__.py"),
    ]
    if specification["kind"] == "bfcl":
        paths += [deployment["corpus"], str(Path(deployment["bfcl_support"]) / "protocol.py")]
    paths += [deployment["libraries"][k] for k in needed]
    # An unchanged __init__.py does not identify a patched SGLang runtime.
    paths += [str(p) for p in sorted((Path(deployment["sglang_python"]) / "sglang").rglob("*.py"))]
    for path in paths:
        if not Path(path).is_file():
            raise ConfigurationError("missing declared dependency: " + path)
    return {path: sha(path) for path in paths}


def make_plan(choice, name, suite=None, indices=None, deployment=None):
    check_name(name)
    from .selection import resolve

    specification = dataset_spec(deployment)
    if suite not in (None, "all"):
        raise ConfigurationError("use --suite all or select input coordinates with --indices")
    if specification["kind"] == "bfcl":
        selected, selection = resolve(indices, inputs=deployment["inputs"] if deployment else None)
    else:
        from constrain_platform.datasets import JsonlDataset

        requested = None if indices is None else [int(value) for value in indices.split(",")]
        cases = JsonlDataset.load(deployment["inputs"], name=specification["name"], indices=requested).cases()
        if not cases or any(case.output_format != "tool_calls" for case in cases):
            raise ConfigurationError(
                "this LLaDA launcher needs nonempty JSONL tool_calls cases; use a JSON model driver for plain JSON"
            )
        selected = [case.index for case in cases]
        selection = dict(
            suite="all" if indices is None else "explicit",
            count=len(cases),
            indices=selected,
            case_ids=[case.case_id for case in cases],
            manifest_sha256=sha(deployment["inputs"]),
        )
    selection.update(kind=specification["kind"], dataset=specification["name"])
    env = choice.environment()
    env.update(
        DCONSTRAIN_QUEUE=name,
        DCONSTRAIN_VARIANTS=",".join(
            strategy.name for strategy in experiment_strategies(choice.commit_policy, choice.confidence)
        ),
        DCONSTRAIN_CASE_INDICES=",".join(map(str, selected)),
        DCONSTRAIN_CASES=selection["suite"] + " fixed corpus",
    )
    if deployment:
        env.update(
            DCONSTRAIN_INPUT_FILE=deployment["inputs"],
            CUDA_VISIBLE_DEVICES=",".join(map(str, deployment["devices"])),
        )
        if specification["kind"] == "bfcl":
            env["DCONSTRAIN_BFCL_INPUT_FILE"] = deployment["corpus"]
        for key, path in deployment["libraries"].items():
            if choice.compiler == "default" and key in ("stack_native", "stack_bridge"):
                continue
            for variable in LIBRARIES[key]:
                env[variable] = path
    identity = dict(
        choice=asdict(choice),
        profile_sha256=sha(PROFILE),
        selection=selection,
        software=software_versions(),
        deployment=deployment,
    )
    return dict(
        schema_version=1,
        root=str(ROOT),
        name=name,
        identity=identity,
        identity_sha256=fingerprint(identity),
        environment=env,
    )


def load_plan(path, *, verify=True):
    plan = json.loads(Path(path).read_text())
    if plan.get("schema_version") != 1 or plan.get("root") != str(ROOT):
        raise ConfigurationError("run manifest belongs to a different runtime root/version")
    identity = plan["identity"]
    if fingerprint(identity) != plan["identity_sha256"]:
        raise ConfigurationError("run identity checksum mismatch")
    choice = RuntimeChoice(**identity["choice"])
    rebuilt = make_plan(
        choice,
        plan["name"],
        indices=",".join(map(str, identity["selection"]["indices"])) or None,
        deployment=identity["deployment"],
    )
    # Selection labels are descriptive; indices and corpus identity are authoritative.
    expected = rebuilt["environment"]
    expected["DCONSTRAIN_CASES"] = plan["environment"]["DCONSTRAIN_CASES"]
    if expected != plan["environment"]:
        raise ConfigurationError("run environment differs from the canonical compiler/profile contract")
    if identity["profile_sha256"] != sha(PROFILE):
        raise ConfigurationError("profile changed after the run was prepared")
    if verify:
        if identity["software"] != software_versions():
            raise ConfigurationError("Python dependencies changed after preflight")
        current = validate_deployment(identity["deployment"], choice)
        if plan.get("dependency_sha256") != current:
            raise ConfigurationError("declared dependency changed after preflight")
    return plan, choice


def verify_environment(plan, env=None):
    env = os.environ if env is None else env
    RuntimeChoice.from_environment(env)
    expected = plan["environment"]
    allowed = set(expected) | {"DCONSTRAIN_RUN_MANIFEST", "DCONSTRAIN_RUN_DIR"}
    extras = sorted(k for k in env if k.startswith(CONTROLLED_PREFIXES) and k not in allowed)
    changed = sorted(k for k, v in expected.items() if env.get(k) != v)
    if extras or changed:
        raise ConfigurationError(
            "runtime environment drift: extra=" + repr(extras) + ", changed=" + repr(changed)
        )


def runtime_contract():
    try:
        path = os.environ["DCONSTRAIN_RUN_MANIFEST"]
    except KeyError as error:
        raise ConfigurationError(
            "start through python -m integration.launch; a checked run manifest is required"
        ) from error
    plan, choice = load_plan(path)
    verify_environment(plan)
    return plan, choice
