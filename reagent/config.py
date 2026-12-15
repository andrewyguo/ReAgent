"""Layered configuration.

    configs/ours.yaml               the method as run for the paper
    configs/tasks/<task>.yaml       task-specific settings (the annotator, ...)
    configs/classes/<class>.yaml    class identity, where its data is, class-specific values; its
                                    `per_real_n: {<N>: {...}}` block applies to budget N only
                                    (right after the class file)
    configs/ablations/<name>.yaml   one overlay per --ablate name, in the order given
    --set key.path=value            last

Each layer is deep-merged over the ones before it: mappings merge key by key, anything else is
replaced. An overlay value written `x<k>` (e.g. `n_scenes: x10`) multiplies the number below it. A class file, an overlay or a --set may only use keys the layers below it define (plus
the few optional ones in OPTIONAL_KEYS), so a misspelt key is an error rather than a setting nobody
reads. The resolved config also records the run's identity under `run:`, and resolve() validates
it: anything a run should not start with raises ConfigError before an image is generated.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO / "configs"
ASSETS = Path(__file__).resolve().parent / "assets"

# Keys an overlay or --set may add although no lower layer defines them. They are read with a
# default by the code that uses them, exactly as in the paper's runs.
OPTIONAL_KEYS = {
    "diagnosis.qwen_model", "diagnosis.qwen_url", "diagnosis.qwen_temperature",
    "diagnosis.qwen_submit_reserve_tokens", "diagnosis.codex_model",
    "diagnosis.codex_reasoning_effort",
}
IDENTITY_BLOCKS = ("class", "data")
PER_REAL_N = "per_real_n"          # defined by the class file only

AUGMENTATIONS = {                            # name -> limits {frac: [min, max], value: [min, max]}
    "motion_blur": {"frac": [0.0, 0.60], "value": [0.005, None]},
    "jpeg": {"frac": [0.0, 1.00], "value": [20, 90]},
}
BACKENDS = ("claude", "qwen", "codex")
CODEX_EFFORTS = ("low", "medium", "high", "xhigh", "max")
FLAGS = ("feedback.model", "feedback.image", "feedback.distribution", "feedback.realization",
         "prompts.factorized", "prompts.plain_output_format", "diagnosis.enabled",
         "forbid_claude")


class ConfigError(ValueError):
    pass


def available(kind: str, config_dir: Path = CONFIG_DIR) -> list[str]:
    """Names of the classes, tasks or ablations that have a config file."""
    return sorted(p.stem for p in (Path(config_dir) / kind).glob("*.yaml"))


def load_layer(path: Path) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(d, dict):
        raise ConfigError(f"{path}: a config layer must be a mapping")
    return d


def _scale(old, v):
    """`x<k>` over a number: the number times k (an int stays an int when k is one)."""
    if isinstance(v, str) and v.startswith("x") and isinstance(old, (int, float)) \
            and not isinstance(old, bool):
        try:
            k = float(v[1:])
        except ValueError:
            return v
        out = old * k
        return int(out) if isinstance(old, int) and float(out).is_integer() else out
    return v


def deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(_scale(dst.get(k), v))
    return dst


def key_paths(d: dict, prefix: str = "") -> set[str]:
    """Every dotted key path in `d`, for mappings and leaves alike."""
    out = set()
    for k, v in d.items():
        p = f"{prefix}{k}"
        out.add(p)
        if isinstance(v, dict):
            out |= key_paths(v, p + ".")
    return out


def _check_known(layer: dict, known: set[str], what: str, extra: tuple = ()) -> None:
    unknown = sorted(p for p in key_paths(layer)
                     if p not in known and p not in OPTIONAL_KEYS
                     and not any(p == b or p.startswith(b + ".") for b in extra))
    if unknown:
        raise ConfigError(f"{what} sets keys no config defines: {', '.join(unknown)}")


def parse_set(expr: str) -> tuple[list[str], object]:
    """`a.b.c=value` -> (['a', 'b', 'c'], value), the value parsed as YAML (`1.0`, `null`, `[a, b]`)."""
    if "=" not in expr:
        raise ConfigError(f"--set {expr!r}: expected key.path=value")
    key, raw = expr.split("=", 1)
    keys = [k for k in key.strip().split(".") if k]
    if not keys:
        raise ConfigError(f"--set {expr!r}: empty key")
    return keys, yaml.safe_load(raw) if raw.strip() else None


def _nest(keys: list[str], value) -> dict:
    out = value
    for k in reversed(keys):
        out = {k: out}
    return out


def get(cfg: dict, path: str, default=None):
    cur = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def resolve(cls: str, real_n: int, *, task: str | None = None, seed: int = 0,
            ablations: list | tuple = (), sets: list | tuple = (), seed_key: str | None = None,
            config_dir: Path = CONFIG_DIR) -> dict:
    """The resolved, validated config of one run."""
    config_dir = Path(config_dir)
    cls_path = config_dir / "classes" / f"{cls}.yaml"
    if not cls_path.exists():
        raise ConfigError(f"no class config {cls_path} (have: {', '.join(available('classes', config_dir))})")
    cls_layer = load_layer(cls_path)
    cls_task = (cls_layer.get("class") or {}).get("task")
    if task is not None and cls_task is not None and task != cls_task:
        raise ConfigError(f"class {cls!r} is a {cls_task} class, not {task}")
    task = task or cls_task
    task_path = config_dir / "tasks" / f"{task}.yaml"
    if not task_path.exists():
        raise ConfigError(f"no task config {task_path} (have: {', '.join(available('tasks', config_dir))})")

    cfg = load_layer(config_dir / "ours.yaml")
    deep_merge(cfg, load_layer(task_path))
    per_real_n = cls_layer.pop(PER_REAL_N, None) or {}
    _check_known(cls_layer, key_paths(cfg), f"class config {cls_path.name}", extra=IDENTITY_BLOCKS)
    deep_merge(cfg, cls_layer)
    for n, layer in per_real_n.items():
        if not isinstance(layer, dict):
            raise ConfigError(f"{cls_path.name}: {PER_REAL_N}.{n} must be a mapping")
        _check_known(layer, key_paths(cfg), f"class config {cls_path.name} ({PER_REAL_N}.{n})")
    deep_merge(cfg, per_real_n.get(int(real_n)) or {})
    for name in ablations:
        path = config_dir / "ablations" / f"{name}.yaml"
        if not path.exists():
            raise ConfigError(f"no ablation {name!r} (have: {', '.join(available('ablations', config_dir))})")
        layer = load_layer(path)
        _check_known(layer, key_paths(cfg), f"ablation {name!r}")
        deep_merge(cfg, layer)
    for expr in sets:
        keys, value = parse_set(expr)
        layer = _nest(keys, value)
        _check_known(layer, key_paths(cfg), f"--set {expr!r}")
        deep_merge(cfg, layer)

    real_n, seed = int(real_n), int(seed)
    if get(cfg, "prompts.seed") == "run":        # the task seeds the scene writer with the run's seed
        cfg["prompts"]["seed"] = seed
    cfg["run"] = {"task": task, "class": cls, "real_n": real_n, "seed": seed,
                  "ablations": list(ablations), "sets": list(sets),
                  "seed_key": seed_key or f"{cls}/fold{real_n:04d}_r{seed}"}
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    """Raise ConfigError listing everything wrong with `cfg`. Normalises augment.mode in place."""
    errs = []
    ident = cfg.get("class") or {}
    for k in ("name", "display", "task"):
        if not isinstance(ident.get(k), str) or not ident.get(k):
            errs.append(f"class.{k} must be a non-empty string (class config)")
    data = cfg.get("data") or {}
    if not isinstance(data.get("dir"), str) or not data.get("dir"):
        errs.append("data.dir must name the class's directory under the data root (class config)")
    if (cfg.get("run") or {}).get("real_n", 1) <= 0:
        errs.append("real_n must be positive")

    for path in FLAGS:
        if not isinstance(get(cfg, path), bool):
            errs.append(f"{path}={get(cfg, path)!r} must be true or false")

    aug = cfg.get("augment") or {}
    mode = aug.get("mode")
    if mode is False:                   # YAML reads an unquoted `off` as false
        mode = "off"
    if mode is True:
        errs.append("augment.mode is the YAML boolean true; write `fixed` (or `off`)")
    elif str(mode).strip().lower() not in ("fixed", "off"):
        errs.append(f"augment.mode={mode!r} must be fixed or off")
    else:
        aug["mode"] = str(mode).strip().lower()
    for name, p in (aug.get("params") or {}).items():
        lim = AUGMENTATIONS.get(name)
        if lim is None:
            errs.append(f"augment.params.{name}: unknown augmentation (known: {', '.join(AUGMENTATIONS)})")
            continue
        try:
            frac, lo, hi = (float(p[k]) for k in ("frac", "lo", "hi"))
        except (TypeError, KeyError, ValueError):
            errs.append(f"augment.params.{name} needs numeric frac, lo and hi")
            continue
        fmin, fmax = lim["frac"]
        vmin, vmax = lim["value"]
        if not fmin <= frac <= fmax:
            errs.append(f"augment.params.{name}.frac={frac} outside [{fmin}, {fmax}]")
        if lo > hi:
            errs.append(f"augment.params.{name}: lo {lo} > hi {hi}")
        for k, v in (("lo", lo), ("hi", hi)):
            if v < vmin or (vmax is not None and v > vmax):
                errs.append(f"augment.params.{name}.{k}={v} outside [{vmin}, {vmax}]")

    diag = cfg.get("diagnosis") or {}
    backend = str(diag.get("backend") or "").strip().lower()
    if backend not in BACKENDS:
        errs.append(f"diagnosis.backend={diag.get('backend')!r} must be one of {', '.join(BACKENDS)}")
    if backend == "codex":
        if not isinstance(diag.get("codex_model"), str) or not diag["codex_model"].strip():
            errs.append("diagnosis.backend=codex needs diagnosis.codex_model (pinned, e.g. gpt-6.1-terra)")
        eff = diag.get("codex_reasoning_effort")
        if eff is not None and str(eff).lower() not in CODEX_EFFORTS:
            errs.append(f"diagnosis.codex_reasoning_effort={eff!r} must be one of {', '.join(CODEX_EFFORTS)}")

    if cfg.get("forbid_claude") is True and get(cfg, "diagnosis.enabled") is True:
        bad = []
        if backend not in ("qwen", "codex"):
            bad.append("diagnosis.backend")
        if str(get(cfg, "styles.backend") or "claude").lower() != "qwen":
            bad.append("styles.backend")
        if get(cfg, "feedback.image") is True and \
                str(get(cfg, "image_feedback.backend") or "claude").lower() != "qwen":
            bad.append("image_feedback.backend")
        if bad:
            errs.append("forbid_claude is true, but these would call Claude: " + ", ".join(bad))

    style_backend = str(get(cfg, "styles.backend") or "").strip().lower()
    image_backend = str(get(cfg, "image_feedback.backend") or "").strip().lower()
    for key, val in (("styles.backend", style_backend), ("image_feedback.backend", image_backend)):
        if val not in ("claude", "qwen"):
            errs.append(f"{key}={val!r} must be claude or qwen")
    if ident.get("task") == "classification":
        # the paper's classification harness ran every agent on Claude, and had no other path
        on_other = [k for k, v in (("diagnosis.backend", backend), ("styles.backend", style_backend),
                                   ("image_feedback.backend", image_backend)) if v != "claude"]
        if on_other:
            errs.append(f"classification runs its agents on Claude: {', '.join(on_other)} must be "
                        f"claude")
    elif image_backend == "claude":
        errs.append(f"image_feedback.backend=claude: the image agent's Claude form (confusion-pair "
                    f"collages) is classification's; {ident.get('task')} runs it on qwen")

    budget = cfg.get("budget") or {}
    for k in ("images_per_iter", "max_iters"):
        if not isinstance(budget.get(k), int) or budget[k] <= 0:
            errs.append(f"budget.{k}={budget.get(k)!r} must be a positive integer")
    t = budget.get("target_images")
    if t is not None and (not isinstance(t, int) or t <= 0):
        errs.append(f"budget.target_images={t!r} must be a positive integer or null")

    prompts = cfg.get("prompts") or {}
    for k in ("n_scenes", "batch_size", "exemplars_per_batch", "max_tokens", "max_retries"):
        lowest = 0 if k in ("exemplars_per_batch", "max_retries") else 1
        if not isinstance(prompts.get(k), int) or prompts[k] < lowest:
            errs.append(f"prompts.{k}={prompts.get(k)!r} must be an integer >= {lowest}")
    task_dir = f"{ident.get('task')}/"
    for k, sub, required in (("guide", "", True), ("exemplars", "exemplars/", False),
                             ("additional_instructions", "additional_instructions/", False)):
        v = prompts.get(k)
        if v is None and not required:
            continue
        if not isinstance(v, str) or Path(v).name != v:
            errs.append(f"prompts.{k}={v!r} must be a file name in "
                        f"reagent/assets/prompt/{task_dir}{sub}")
        elif not (ASSETS / "prompt" / task_dir / sub / v).exists():
            errs.append(f"prompts.{k}: no file reagent/assets/prompt/{task_dir}{sub}{v}")
    pseed = prompts.get("seed")
    if pseed is not None and (not isinstance(pseed, int) or isinstance(pseed, bool)):
        errs.append(f"prompts.seed={pseed!r} must be an integer, null (unseeded) or `run`")
    if ident.get("task") == "classification":
        devices = get(cfg, "training.devices")
        spec = (devices if isinstance(devices, (list, tuple))
                else [d for d in str(devices).split(",") if d.strip()])
        if str(devices).strip().lower() == "auto" or len(spec) != 1:
            errs.append(f"training.devices={devices!r}: classification trains on one GPU (e.g. \"0\")")
        alloc = cfg.get("allocation") or {}
        for k, lowest in (("attempts", 1), ("min_share_divisor", 1), ("max_tokens", 1)):
            if not isinstance(alloc.get(k), int) or alloc[k] < lowest:
                errs.append(f"allocation.{k}={alloc.get(k)!r} must be an integer >= {lowest}")
        if not isinstance(alloc.get("temperature"), (int, float)):
            errs.append(f"allocation.temperature={alloc.get('temperature')!r} must be a number")
    head_seed = get(cfg, "train.head_init_seed", 0)
    if head_seed is not None and (not isinstance(head_seed, int) or isinstance(head_seed, bool)):
        errs.append(f"train.head_init_seed={head_seed!r} must be an integer or null (unseeded)")

    if errs:
        raise ConfigError("invalid config:\n  " + "\n  ".join(errs))


def method_part(cfg: dict) -> dict:
    """What makes two runs the same experiment: every resolved setting except where the servers
    are. The lists of overlays and --set values that produced them are provenance, not settings."""
    out = {k: v for k, v in cfg.items() if k != "servers"}
    out["run"] = {k: v for k, v in (cfg.get("run") or {}).items() if k not in ("ablations", "sets")}
    return out


HEADER = """\
# The resolved configuration of this run: configs/ours.yaml, the task and class files, the
# ablation overlays and the --set values, merged and validated (reagent/config.py). Written when
# the run was created; a later start with different settings is refused, except an extension
# (scripts/run.py --extend), which is recorded in config_history.yaml.
"""
HISTORY_FILE = "config_history.yaml"
HISTORY_HEADER = """\
# The run's extensions (scripts/run.py --extend): each changed the settings from iteration
# `from_iter` on. `changes` maps a setting to its value before (`old`) and after (`new`); a side
# that is missing means the setting was absent there. config.yaml holds the settings after the last.
"""
# What an extension may not change: the run's identity.
IDENTITY_PATHS = ("run.task", "run.class", "run.real_n", "run.seed", "class", "data")


def dump(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, width=100, allow_unicode=True,
                          default_flow_style=False)


def _leaves(d: dict, prefix: str = "") -> dict:
    """{dotted path: value} for every leaf; a list or an empty mapping is a leaf."""
    out = {}
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_leaves(v, p + "."))
        else:
            out[p] = v
    return out


def config_diff(old: dict, new: dict) -> dict:
    """The settings that differ between two resolved configs (server addresses and provenance
    excepted): {path: {"old": v, "new": v}}, a side missing where the setting is absent."""
    a, b = _leaves(method_part(old)), _leaves(method_part(new))
    out = {}
    for p in sorted(set(a) | set(b)):
        if p in a and p in b and a[p] == b[p]:
            continue
        out[p] = {**({"old": a[p]} if p in a else {}), **({"new": b[p]} if p in b else {})}
    return out


def apply_changes(cfg: dict, changes: dict) -> dict:
    """`cfg` with an extension's changes applied (a copy)."""
    out = copy.deepcopy(cfg)
    for p, ch in changes.items():
        keys = p.split(".")
        cur = out
        for k in keys[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {}
            cur = cur[k]
        if "new" in ch:
            cur[keys[-1]] = copy.deepcopy(ch["new"])
        else:
            cur.pop(keys[-1], None)
    return out


def _before(cfg: dict, changes: dict) -> bool:
    """Whether `cfg` holds an extension's `old` side at every setting it changed (so the extension
    applies to it): a command never has its own values overridden by the recorded history."""
    leaves = _leaves(method_part(cfg))
    return all((p in leaves) == ("old" in ch) and (p not in leaves or leaves[p] == ch["old"])
               for p, ch in changes.items())


def config_sha(cfg: dict) -> str:
    """A fingerprint of the settings (method_part), which every iteration's summary records."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(method_part(cfg), sort_keys=True, default=str).encode()).hexdigest()


def load_history(out_dir: Path) -> list:
    p = Path(out_dir) / HISTORY_FILE
    return (yaml.safe_load(p.read_text()) or []) if p.exists() else []


def open_resolved(cfg: dict, out_dir: Path) -> dict:
    """The settings a start of the run in `out_dir` runs with. A new run: `cfg` (config.yaml is
    written). An existing one: `cfg` must describe it, either with config.yaml's settings or, for
    an extended run, with the settings of the command that started it or of any of its extensions,
    which the recorded extensions then bring up to date. Returns config.yaml's settings with
    `cfg`'s server addresses; anything else raises ConfigError."""
    path = Path(out_dir) / "config.yaml"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(HEADER + dump(cfg))
        return cfg
    saved = yaml.safe_load(path.read_text()) or {}
    history = load_history(out_dir)
    for k in range(len(history) + 1):           # cfg = the settings before extension k
        effective = cfg
        for entry in history[k:]:
            if not _before(effective, entry["changes"]):
                break
            effective = apply_changes(effective, entry["changes"])
        else:
            if method_part(effective) == method_part(saved):
                return effective
    ext = (f" It was extended {len(history)} time(s) (config_history.yaml): re-run the command that "
           f"started it or its last --extend command, or extend it again with --extend."
           if history else "")
    raise ConfigError(f"{path} describes a different run (differs at: "
                      f"{', '.join(list(config_diff(saved, cfg))[:12])}).{ext} Resume with the same "
                      f"settings, or start a new run directory.")


def save_resolved(cfg: dict, out_dir: Path) -> Path:
    """Write `<out_dir>/config.yaml`, or check that the one there describes the same run."""
    open_resolved(cfg, out_dir)
    return Path(out_dir) / "config.yaml"


def extend_resolved(cfg: dict, out_dir: Path, from_iter: int, command: list | None = None) -> dict:
    """Extend the run in `out_dir`: from iteration `from_iter` on it runs with `cfg`. The change is
    recorded in config_history.yaml, and config.yaml becomes `cfg`. Refused if the run's identity
    would change, or if nothing changes."""
    from datetime import datetime, timezone
    path = Path(out_dir) / "config.yaml"
    if not path.exists():
        raise ConfigError(f"--extend: no run at {out_dir} (no config.yaml)")
    saved = yaml.safe_load(path.read_text()) or {}
    moved = [p for p in IDENTITY_PATHS if get(saved, p) != get(cfg, p)]
    if moved:
        raise ConfigError(f"--extend may not change the run's identity ({', '.join(moved)}); "
                          f"start a new run directory")
    changes = config_diff(saved, cfg)
    if not changes:
        raise ConfigError("--extend: the command describes the run as it is; nothing to extend")
    history = load_history(out_dir)
    history.append({"from_iter": int(from_iter),
                    "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "config_sha256_before": config_sha(saved), "config_sha256": config_sha(cfg),
                    "command": list(command) if command else None,
                    "changes": changes})
    tmp = path.with_name("config.yaml.tmp")
    tmp.write_text(HEADER + dump(cfg))
    (Path(out_dir) / HISTORY_FILE).write_text(
        HISTORY_HEADER + yaml.safe_dump(history, sort_keys=False, width=100, allow_unicode=True))
    tmp.replace(path)
    return cfg
