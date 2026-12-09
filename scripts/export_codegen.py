"""Snapshot Resselt models with torch.fx and generate the Rust exporter's model code.

``snapshot`` loads a checkpoint through Resselt, finds the architecture's
``nn.Module`` classes with ``inspect``, and traces every instance of them with
``torch.fx``, keeping child modules as leaves. It writes each instance's class,
settings, parameters, children and traced graph to a JSON snapshot.

``generate`` merges all snapshots of a family into Rust in
``crates/umzi-export/src/generated/<family>.rs``: one struct per class (an enum
when instances differ in structure or dataflow), a loader that rebuilds the
model from a state dictionary, and the traced forward of every class the family
does not lower by hand.

    python scripts/export_codegen.py snapshot gaterv3 decompress models/1x_umzi_digital_decompress_gaterv3_1.pth
    python scripts/export_codegen.py generate gaterv3
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "crates" / "umzi-export" / "snapshots"
GENERATED = ROOT / "crates" / "umzi-export" / "src" / "generated"


def encode(value):
    import torch
    from torch import fx

    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, fx.Node):
        return {"node": value.name}
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, tuple | list):
        return {"list": [encode(v) for v in value]}
    if value is Ellipsis:
        return {"ellipsis": True}
    if isinstance(value, slice):
        return {"slice": [encode(value.start), encode(value.stop), encode(value.step)]}
    raise TypeError(f"Cannot snapshot graph argument {value!r}")


def function_name(target) -> str:
    module = getattr(target, "__module__", None) or "builtins"
    return f"{module.removeprefix('_')}.{target.__name__}"


def trace(module) -> list[dict]:
    from torch import fx

    class ChildLeaves(fx.Tracer):
        def is_leaf_module(self, m, module_qualified_name):
            return True

    # A static forward has no self; trace the bare function.
    static = isinstance(inspect.getattr_static(type(module), "forward"), staticmethod)
    nodes = []
    for node in ChildLeaves().trace(type(module).forward if static else module).nodes:
        target = function_name(node.target) if node.op == "call_function" else node.target
        nodes.append({
            "name": node.name,
            "op": node.op,
            "target": target,
            "args": [encode(a) for a in node.args],
            "kwargs": {k: encode(v) for k, v in node.kwargs.items()},
        })
    return nodes


def settings(module) -> dict:
    values: dict[str, object] = {}
    for key, value in vars(module).items():
        if key.startswith("_") or key == "training":
            continue
        if isinstance(value, tuple):
            value = list(value)
        if value is None or isinstance(value, bool | int | float | str):
            values[key] = value
        elif isinstance(value, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            values[key] = value
    return values


def snapshot(family: str, name: str, checkpoint: Path) -> None:
    import torch
    from torch import nn

    from umzi_native.exporter._loader import load_checkpoint

    model, state = load_checkpoint(checkpoint)
    arch = inspect.getmodule(type(model))
    if arch is None:
        raise ValueError(f"Cannot find the module defining {type(model).__name__}")
    classes = {
        cls
        for _, cls in inspect.getmembers(arch, inspect.isclass)
        if issubclass(cls, nn.Module) and cls.__module__ == arch.__name__
    }
    # Helpers the architecture imports from outside torch, such as Resselt's DySample.
    classes |= {type(m) for m in model.modules() if not type(m).__module__.startswith("torch.")}
    instances = []
    untraced: dict[str, str] = {}
    with torch.inference_mode():
        model.eval()
        for path, module in model.named_modules():
            own = type(module) in classes
            graph = None
            if own:
                # A forward torch.fx cannot trace, such as one assigning into a slice,
                # must be lowered by hand.
                try:
                    graph = trace(module)
                except Exception as error:
                    untraced.setdefault(type(module).__name__, f"{type(error).__name__}: {error}")
            instances.append({
                "path": path,
                "class": type(module).__name__,
                "arch": own,
                "attrs": settings(module),
                "params": [
                    [key, list(value.shape)]
                    for key, value in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]
                    if value is not None
                ],
                "children": [[key, type(child).__name__] for key, child in module.named_children()],
                "graph": graph,
            })
    model_keys = set(model.state_dict())
    data = {
        "family": family,
        "name": name,
        "checkpoint": checkpoint.name,
        "arch_module": arch.__name__,
        "classes": sorted(cls.__name__ for cls in classes),
        "extra_tensors": sorted(key for key in state if key not in model_keys),
        "untraced": untraced,
        "instances": instances,
    }
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOTS / f"{family}-{name}.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path.relative_to(ROOT)}: {len(instances)} modules")


# Classes whose forward the family lowers by hand into fused kernel operations.
# Every other architecture class gets its traced forward generated.
LOWERED = {
    "gaterv2": {
        "Attention",
        "GatedCNNBlock",
        "InceptionDWConv2d",
        "MetaGated",
        "RMSNorm",
        "SimpleGate",
    },
    "gaterv3": {
        "Attention",
        "Conv3XC",
        "GatedCNNBlock",
        "InceptionDWConv2d",
        "MetaGated",
        "RMSNorm",
        "SimpleGate",
        "SPAB",
    },
    "smosr": {"ConvNXC", "DOConv2d", "SMB"},
    "mosr": {"DySample", "GatedCNNBlock", "GPS", "LayerNorm"},
    "figsr": {
        "CustomIrfft2Wrap",
        "CustomRfft2Wrap",
        "FourierUnit",
        "GatedCNNBlock",
        "InceptionConv2d",
        "RMSNorm",
    },
    "moesr": {"GatedCNNBlock", "InceptionDWConv2d", "LayerNorm"},
    "gfisrv2": {
        "FourierUnit",
        "GatedCNNBlock",
        "InceptionDWConv2d",
        "RMSNorm",
    },
}
# torch.nn leaf modules with a hand-written Rust counterpart in `nn.rs`.
BUILTINS = {
    "AdaptiveAvgPool2d",
    "Conv2d",
    "GELU",
    "Identity",
    "LeakyReLU",
    "Mish",
    "PixelShuffle",
    "PixelUnshuffle",
    "SiLU",
}


RUST_KEYWORDS = {
    "as",
    "box",
    "fn",
    "impl",
    "in",
    "let",
    "loop",
    "match",
    "mod",
    "move",
    "ref",
    "self",
    "type",
    "use",
    "where",
}


def var(name: str) -> str:
    return f"r#{name}" if name in RUST_KEYWORDS else name


def indexed_lengths(graph: list[dict]) -> dict[str, int]:
    """Entry counts of ModuleLists the traced forward unrolls, such as gater_encode.3."""
    lengths: dict[str, int] = {}
    for node in graph:
        field, _, index = str(node["target"]).partition(".")
        if node["op"] == "call_module" and index.isdigit():
            lengths[field] = max(lengths.get(field, 0), int(index) + 1)
    return lengths


def camel(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[_.]", name) if part)


def ident(name: str) -> str:
    return f"_{name}" if name[:1].isdigit() else name


def common_attrs(instances: list[dict]) -> dict:
    first, *rest = (i["attrs"] for i in instances)
    return {k: v for k, v in first.items() if all(k in other and other[k] == v for other in rest)}


def rust_attr(value) -> str:
    if value is None:
        return "Attr::None"
    if isinstance(value, bool):
        return f"Attr::Bool({str(value).lower()})"
    if isinstance(value, int):
        return f"Attr::Ints(&[{value}])"
    if isinstance(value, float):
        return f"Attr::Float({value!r})"
    if isinstance(value, str):
        return f"Attr::Str({json.dumps(value)})"
    return f"Attr::Ints(&[{', '.join(map(str, value))}])"


def rust_attrs(attrs: dict) -> str:
    return "&[" + ", ".join(f"({json.dumps(k)}, {rust_attr(v)})" for k, v in sorted(attrs.items())) + "]"


def rust_arg(value, nodes: set[str]) -> str:
    if isinstance(value, dict):
        if "node" in value:
            return f"{var(value['node'])}.clone()"
        if "list" in value:
            return "Value::List(vec![" + ", ".join(rust_arg(v, nodes) for v in value["list"]) + "])"
        if "slice" in value:
            return "Value::slice([" + ", ".join(rust_arg(v, nodes) for v in value["slice"]) + "])"
        if "ellipsis" in value:
            return "Value::Ellipsis"
    if value is None:
        return "Value::None"
    if isinstance(value, bool):
        return f"Value::Bool({str(value).lower()})"
    if isinstance(value, int):
        return f"Value::Int(Some({value}))"
    if isinstance(value, float):
        return f"Value::Float({value!r})"
    if isinstance(value, str):
        return f"Value::Str({json.dumps(value)})"
    raise TypeError(f"Cannot generate a Rust value for {value!r}")


class Generator:
    def __init__(self, family: str, snapshots: list[dict]):
        self.family = family
        self.lowered = LOWERED.get(family, set())
        self.instances: list[dict] = []
        self.roots: list[dict] = []
        self.untraced: dict[str, str] = {}
        for snap in snapshots:
            self.untraced.update(snap.get("untraced", {}))
            by_path = {i["path"]: dict(i) for i in snap["instances"]}
            for inst in reversed(list(by_path.values())):
                prefix = f"{inst['path']}." if inst["path"] else ""
                inst["kids"] = [(name, by_path[prefix + name]) for name, _ in inst["children"]]
                inst["tensors"] = bool(inst["params"]) or any(kid["tensors"] for _, kid in inst["kids"])
            self.instances += by_path.values()
            self.roots.append(by_path[""])
        self.types: dict[str, dict] = {}  # Rust type name -> {"kind", "code", "needs", ...}
        self.order: list[str] = []

    def add_type(self, name: str, info: dict) -> None:
        if name in self.types:
            raise ValueError(f"Duplicate generated type {name}")
        self.types[name] = info
        self.order.append(name)

    # Structure ---------------------------------------------------------------

    def variant_key(self, inst: dict) -> str:
        graph = inst["graph"] if inst["class"] not in self.lowered else None
        return json.dumps([[n for n, _ in inst["kids"]], [p for p, _ in inst["params"]], graph])

    def class_type(self, cls: str) -> str:
        ty = cls[:1].upper() + cls[1:]  # Resselt names some classes in lowercase, such as mosr
        if ty in self.types:
            return ty
        groups: dict[str, list[dict]] = {}
        for inst in self.instances:
            if inst["class"] == cls:
                groups.setdefault(self.variant_key(inst), []).append(inst)
        variants = list(groups.values())
        if len(variants) == 1:
            self.struct(ty, variants[0])
        else:
            self.add_type(ty, {"kind": "enum", "variants": []})
            names = [f"{ty}V{i}" for i in range(len(variants))]
            for name, insts in zip(names, variants, strict=True):
                self.struct(name, insts)
            self.types[ty]["variants"] = [(name, name, None) for name in names]
        return ty

    def field(self, owner: str, name: str, kids: list[dict]) -> dict:
        """Rust type and loader for one field, given its instances across the model."""
        classes = sorted({k["class"] for k in kids})
        attrs = rust_attrs(common_attrs(kids))
        if all(k["arch"] for k in kids):
            if len(classes) == 1:
                ty = self.class_type(classes[0])
            else:
                ty = owner + camel(name)
                self.add_type(ty, {"kind": "enum", "variants": [(c, self.class_type(c), None) for c in classes]})
            return self.loaded(ty, attrs)
        if len(classes) != 1:
            if not all(k["arch"] or k["class"] in BUILTINS | {"Sequential"} for k in kids):
                raise ValueError(f"{owner}.{name} mixes module classes {classes}")
            # Each class loads with the settings its own instances share.
            ty = owner + camel(name)
            variants = []
            for c in classes:
                group = [k for k in kids if k["class"] == c]
                if group[0]["arch"]:
                    cty = self.class_type(c)
                elif c == "Sequential":
                    cty = self.field(ty, c, group)["ty"]  # a typed tuple, or a Seq the enum cannot load
                else:
                    cty = f"nn::{c}"
                variants.append((c, cty, rust_attrs(common_attrs(group))))
            self.add_type(ty, {"kind": "enum", "variants": variants})
            return self.loaded(ty, attrs)
        cls = classes[0]
        if cls in BUILTINS:
            return self.loaded(f"nn::{cls}", attrs)
        if cls not in ("Sequential", "ModuleList"):
            raise ValueError(f"{owner}.{name}: no Rust counterpart for torch.nn.{cls}")
        lists = [[kid for _, kid in k["kids"]] for k in kids]
        elements = [e for items in lists for e in items]
        same = len({e["class"] for e in elements}) == 1 and all(
            common_attrs([items[i] for items in lists if len(items) > i]) == common_attrs(elements)
            for i in range(max(map(len, lists)))
        )
        if cls == "ModuleList" or same:
            item = self.field(owner, name + "Item", elements)
            wrap = "Vec" if cls == "ModuleList" else "Seq"
            load = f"l.list({{p}}, |l, p| {item['result'].format(p='p')})?"
            return {
                "ty": f"{wrap}<{item['ty']}>",
                "load": f"Seq({load})" if wrap == "Seq" else load,
                "needs": item["needs"],
                "list": True,
            }
        if len({len(items) for items in lists}) != 1:
            return self.stretch(owner, name, lists, attrs)
        ty = owner + camel(name)
        items = [self.field(ty, f"_{i}", [items[i] for items in lists]) for i in range(len(lists[0]))]
        with_tensors = [str(i) for i in range(len(items)) if any(items_[i]["tensors"] for items_ in lists)]
        self.add_type(ty, {"kind": "tuple", "items": items, "names": with_tensors})
        return self.loaded(ty, attrs)

    def stretch(self, owner: str, name: str, lists: list[list[dict]], attrs: str) -> dict:
        """A Sequential whose length varies: fixed head and tail modules around
        a body that repeats the one class whose count varies."""
        classes = {e["class"] for items in lists for e in items}
        varying = [c for c in classes if len({sum(e["class"] == c for e in items) for items in lists}) > 1]
        if len(varying) != 1:
            raise ValueError(f"{owner}.{name}: Sequential lengths vary in classes {sorted(varying)}")
        body_class = varying[0]
        spans = {
            (
                next(i for i, e in enumerate(items) if e["class"] == body_class),
                next(i for i, e in enumerate(reversed(items)) if e["class"] == body_class),
            )
            for items in lists
        }
        if len(spans) != 1:
            raise ValueError(f"{owner}.{name}: the {body_class} run starts or ends at different places")
        head, tail = spans.pop()
        bodies = [items[head : len(items) - tail] for items in lists]
        body = [e for items in bodies for e in items]
        if any(e["class"] != body_class for e in body) or not all(e["tensors"] for e in body):
            raise ValueError(f"{owner}.{name}: the {body_class} run is interrupted or has no tensors")
        ty = owner + camel(name)
        heads = [self.field(ty, f"_{i}", [items[i] for items in lists]) for i in range(head)]
        tails = [self.field(ty, f"_t{j}", [items[len(items) - tail + j] for items in lists]) for j in range(tail)]
        item = self.field(ty, "Item", body)
        info = {
            "kind": "stretch",
            "head": heads,
            "head_tensors": [any(items[i]["tensors"] for items in lists) for i in range(head)],
            "body": item,
            "tail": tails,
            "tail_tensors": [any(items[len(items) - tail + j]["tensors"] for items in lists) for j in range(tail)],
        }
        self.add_type(ty, info)
        return self.loaded(ty, attrs)

    @staticmethod
    def loaded(ty: str, attrs: str) -> dict:
        result = f"{ty}::load(l, {{p}}, {attrs})"
        return {"ty": ty, "result": result, "load": result + "?", "needs": [ty]}

    def struct(self, name: str, insts: list[dict]) -> None:
        self.add_type(name, {"kind": "struct"})
        first = insts[0]
        fields = []
        for i, (child, _) in enumerate(first["kids"]):
            kids = [inst["kids"][i][1] for inst in insts]
            info = self.field(name, child, kids)
            info["name"] = child
            info["tensors"] = any(k["tensors"] for k in kids)
            # Some instances have no tensors here, such as an Identity shortcut.
            info["optional"] = info["tensors"] and not all(k["tensors"] for k in kids)
            fields.append(info)
        glue = first["class"] not in self.lowered
        if glue and first["arch"] and first["graph"] is None:
            raise ValueError(
                f"torch.fx cannot trace {first['class']}.forward ({self.untraced.get(first['class'])}); "
                f"add it to LOWERED[{self.family!r}] and lower it by hand"
            )
        self.types[name].update({
            "fields": fields,
            "params": [p for p, _ in first["params"]],
            "attrs": common_attrs(insts),
            "graph": first["graph"] if glue else None,
            "lengths": indexed_lengths(first["graph"]) if glue else {},
        })

    # Code --------------------------------------------------------------------

    def struct_code(self, name: str, info: dict) -> str:
        fields = "".join(f"    pub {ident(f['name'])}: {f['ty']},\n" for f in info["fields"])
        params = "".join(f"    pub {p}: Tensor,\n" for p in info["params"])
        names = [f["name"] for f in info["fields"] if f["tensors"] and not f["optional"]] + info["params"]
        optional = [f["name"] for f in info["fields"] if f["optional"]]
        loads = "".join(
            f"            {ident(f['name'])}: {self.call(f, f'&join(p, {json.dumps(f["name"])})')},\n"
            for f in info["fields"]
        )
        loads += "".join(f"            {p}: l.tensor(p, {json.dumps(p)})?,\n" for p in info["params"])
        checks = ""
        if info["graph"] is not None:
            for field, length in info["lengths"].items():
                checks += (
                    f"        if model.{ident(field)}.len() != {length} {{\n"
                    f'            return Err(unsupported(format!("{{p}}.{field} has {{}} entries, expected {length}", '
                    f"model.{ident(field)}.len())));\n        }}\n"
                )
        expect = "expect_names_with" if optional else "expect_names"
        extra = f", &[{', '.join(json.dumps(n) for n in sorted(optional))}]" if optional else ""
        return (
            f"#[derive(Debug)]\npub struct {name} {{\n"
            f"    pub path: String,\n    pub attrs: Attrs,\n{fields}{params}}}\n\n"
            f"impl Settings for {name} {{\n    fn path(&self) -> &str {{\n        &self.path\n    }}\n\n"
            "    fn attr(&self, key: &str) -> Option<Attr> {\n"
            "        find(self.attrs, key).or_else(|| find(Self::ATTRS, key))\n    }\n}\n\n"
            f"impl {name} {{\n    pub const ATTRS: Attrs = {rust_attrs(info['attrs'])};\n\n"
            "    pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {\n"
            f"        l.{expect}(p, &[{', '.join(json.dumps(n) for n in sorted(names))}]{extra})?;\n"
            f"        let model = Self {{\n            path: p.to_string(),\n            attrs,\n{loads}        }};\n"
            f"{checks}        Ok(model)\n    }}\n}}\n"
        )

    @staticmethod
    def call(field: dict, prefix: str) -> str:
        return field["load"].format(p=prefix)

    def tuple_code(self, name: str, info: dict) -> str:
        fields = "".join(f"    pub {ident(f'_{i}')}: {f['ty']},\n" for i, f in enumerate(info["items"]))
        loads = "".join(
            f"            _{i}: {self.call(f, f'&join(p, {json.dumps(str(i))})')},\n"
            for i, f in enumerate(info["items"])
        )
        return (
            f"#[derive(Debug)]\npub struct {name} {{\n    pub path: String,\n    pub attrs: Attrs,\n{fields}}}\n\n"
            f"impl {name} {{\n    pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {{\n"
            f"        l.expect_names(p, &[{', '.join(json.dumps(n) for n in info['names'])}])?;\n"
            f"        Ok(Self {{\n            path: p.to_string(),\n            attrs,\n{loads}"
            "        })\n    }\n}\n"
        )

    def stretch_code(self, name: str, info: dict) -> str:
        head, tail = len(info["head"]), len(info["tail"])
        trailing = 0
        for has in reversed(info["tail_tensors"]):
            if has:
                break
            trailing += 1
        fields = "".join(f"    pub _{i}: {f['ty']},\n" for i, f in enumerate(info["head"]))
        fields += f"    pub body: Vec<{info['body']['ty']}>,\n"
        fields += "".join(f"    pub _t{j}: {f['ty']},\n" for j, f in enumerate(info["tail"]))
        names = [f"{i}" for i, has in enumerate(info["head_tensors"]) if has]
        loads = "".join(
            f"            _{i}: {self.call(f, f'&join(p, {json.dumps(str(i))})')},\n"
            for i, f in enumerate(info["head"])
        )
        body = info["body"]["result"].format(p="&join(p, &i.to_string())")
        loads += f"            body: ({head}..n - {tail}).map(|i| {body}).collect::<Result<Vec<_>>>()?,\n"
        loads += "".join(
            f"            _t{j}: {self.call(f, f'&join(p, &(n - {tail - j}).to_string())')},\n"
            for j, f in enumerate(info["tail"])
        )
        tail_names = "".join(
            f"        names.push((n - {tail - j}).to_string());\n" for j, has in enumerate(info["tail_tensors"]) if has
        )
        return (
            f"#[derive(Debug)]\npub struct {name} {{\n    pub path: String,\n    pub attrs: Attrs,\n{fields}}}\n\n"
            f"impl {name} {{\n    pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {{\n"
            f"        // Trailing modules without tensors do not show in the checkpoint.\n"
            f"        let n = l.count(p) + {trailing};\n"
            f"        if n <= {head + tail} {{\n"
            "            return Err(unsupported(format!(\n"
            f'                "{{p}} has {{n}} modules, expected more than {head + tail}"\n'
            "            )));\n"
            "        }\n"
            f"        let mut names: Vec<String> = vec![{', '.join(f'{json.dumps(n)}.to_string()' for n in names)}];\n"
            f"        names.extend(({head}..n - {tail}).map(|i| i.to_string()));\n{tail_names}"
            "        l.expect_names(p, &names.iter().map(String::as_str).collect::<Vec<_>>())?;\n"
            f"        Ok(Self {{\n            path: p.to_string(),\n            attrs,\n{loads}"
            "        })\n    }\n}\n"
        )

    def enum_code(self, name: str, info: dict) -> str:
        variants = "".join(f"    {v}({ty}),\n" for v, ty, _ in info["variants"])
        tries = "".join(
            f"                &|l| Ok(Self::{v}({ty}::load(l, p, {own or 'attrs'})?)),\n"
            for v, ty, own in info["variants"]
        )
        code = (
            f"#[derive(Debug)]\npub enum {name} {{\n{variants}}}\n\n"
            f"impl {name} {{\n    pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {{\n"
            f"        l.one_of(\n            p,\n            &[\n{tries}            ],\n        )\n    }}\n"
        )
        structs = [self.types[ty] for _, ty, _ in info["variants"] if ty in self.types]
        settings = ""
        if len(structs) == len(info["variants"]) and all(s["kind"] == "struct" for s in structs):
            attr_arms = "".join(f"            Self::{v}(m) => m.attr(key),\n" for v, _, _ in info["variants"])
            path_arms = "".join(f"            Self::{v}(m) => m.path(),\n" for v, _, _ in info["variants"])
            settings = (
                f"\nimpl Settings for {name} {{\n    fn path(&self) -> &str {{\n        match self {{\n{path_arms}"
                "        }\n    }\n\n    fn attr(&self, key: &str) -> Option<Attr> {\n"
                f"        match self {{\n{attr_arms}        }}\n    }}\n}}\n"
            )
            # Accessors for fields every variant has with the same type.
            shared = [
                f
                for f in structs[0]["fields"]
                if all(any(g["name"] == f["name"] and g["ty"] == f["ty"] for g in s["fields"]) for s in structs)
            ]
            for f in shared:
                arms = "".join(f"            Self::{v}(m) => &m.{ident(f['name'])},\n" for v, _, _ in info["variants"])
                code += (
                    f"\n    pub fn {ident(f['name'])}(&self) -> &{f['ty']} {{\n"
                    f"        match self {{\n{arms}        }}\n    }}\n"
                )
        return code + "}\n" + settings

    def forward_code(self, name: str, info: dict) -> str:
        """Rust for a traced forward: each graph node becomes one statement."""
        kinds = {f["name"]: f for f in info["fields"]}
        lines = ["        let mut args = args.into_iter();"]
        for node in info["graph"]:
            name_, op, target = node["name"], node["op"], node["target"]
            var_ = var(name_)
            if op == "placeholder":
                default = rust_arg(node["args"][0], set()) if node["args"] else "Value::None"
                lines.append(f"        let {var_} = args.next().unwrap_or({default});")
                continue
            args = "vec![" + ", ".join(rust_arg(a, set()) for a in node["args"]) + "]"
            kwargs = (
                "vec![" + ", ".join(f"({json.dumps(k)}, {rust_arg(v, set())})" for k, v in node["kwargs"].items()) + "]"
            )
            if op == "output":
                lines.append(f"        Ok({rust_arg(node['args'][0], set())})")
            elif op == "call_module":
                field, _, index = target.partition(".")
                if field not in kinds:
                    raise ValueError(f"{name}: graph calls unknown child {target}")
                module = f"self.{ident(field)}" + (f"[{index}]" if index else "")
                lines.append(f"        let {var_} = {module}.forward(b, {args})?;")
            elif op == "get_attr":
                if target not in info["params"]:
                    raise ValueError(f"{name}: graph reads unknown attribute {target}")
                lines.append(f"        let {var_} = Value::Param(self.{target}.clone());")
            elif op == "call_function":
                lines.append(f"        let {var_} = b.call_function({json.dumps(target)}, {args}, {kwargs})?;")
            elif op == "call_method":
                lines.append(f"        let {var_} = b.call_method({json.dumps(target)}, {args}, {kwargs})?;")
            else:
                raise ValueError(f"{name}: unsupported graph node {op}")
        body = "\n".join(lines)
        return (
            f"impl Forward<Lowering> for {name} {{\n"
            f"    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {{\n{body}\n    }}\n}}\n"
        )

    def reachable(self, root: str) -> set[str]:
        """Generated types whose forward is called: the root and what generated forwards call."""
        seen: set[str] = set()
        stack = [root] + [
            n
            for name, info in self.types.items()
            if info["kind"] == "struct" and info["graph"] is not None
            for f in info["fields"]
            for n in f["needs"]
        ]
        while stack:
            name = stack.pop()
            if name in seen or name not in self.types:
                continue
            seen.add(name)
            info = self.types[name]
            if info["kind"] == "enum":
                stack += [ty for _, ty, _ in info["variants"]]
            elif info["kind"] == "tuple":
                stack += [n for item in info["items"] for n in item["needs"]]
            elif info["kind"] == "stretch":
                stack += [n for item in [*info["head"], info["body"], *info["tail"]] for n in item["needs"]]
        return seen

    def render(self, root: str, sources: list[str]) -> str:
        reach = self.reachable(root)
        out = [
            f"//! @generated by scripts/export_codegen.py from {', '.join(sources)}.",
            "//! Do not edit; rerun the script after changing a snapshot.",
            "",
            "use candle_core::Tensor;",
            "",
            f"use crate::{self.family}::Lowering;",
            "use crate::nn::{self, Attr, Attrs, Forward, Loader, Seq, Settings, Value, find, join};",
            "use crate::{Result, unsupported};",
            "",
        ]
        header = len(out)
        for name in self.order:
            info = self.types[name]
            if info["kind"] == "struct":
                out.append(self.struct_code(name, info))
                if info["graph"] is not None:
                    out.append(self.forward_code(name, info))
            elif info["kind"] == "tuple":
                out.append(self.tuple_code(name, info))
                if name in reach:
                    chain = "".join(
                        f"        let x = self._{i}.forward(b, vec![x])?;\n" for i in range(len(info["items"]))
                    )
                    out.append(
                        f"impl Forward<Lowering> for {name} {{\n"
                        "    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {\n"
                        "        let x = nn::single(args)?;\n"
                        f"{chain}        Ok(x)\n    }}\n}}\n"
                    )
            elif info["kind"] == "stretch":
                out.append(self.stretch_code(name, info))
                if name in reach:
                    chain = "".join(
                        f"        let x = self._{i}.forward(b, vec![x])?;\n" for i in range(len(info["head"]))
                    )
                    chain += "        let x = self.body.iter().try_fold(x, |x, m| m.forward(b, vec![x]))?;\n"
                    chain += "".join(
                        f"        let x = self._t{j}.forward(b, vec![x])?;\n" for j in range(len(info["tail"]))
                    )
                    out.append(
                        f"impl Forward<Lowering> for {name} {{\n"
                        "    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {\n"
                        "        let x = nn::single(args)?;\n"
                        f"{chain}        Ok(x)\n    }}\n}}\n"
                    )
            else:
                out.append(self.enum_code(name, info))
                if name in reach:
                    arms = "".join(f"            Self::{v}(m) => m.forward(b, args),\n" for v, _, _ in info["variants"])
                    out.append(
                        f"impl Forward<Lowering> for {name} {{\n"
                        "    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {\n"
                        f"        match self {{\n{arms}        }}\n    }}\n}}\n"
                    )
        code = "\n".join(out)
        # Only families with a uniform nn.Sequential use `Seq`.
        return code if "Seq<" in code else code.replace(" Seq,", "", 1)
        if "unsupported(" not in "\n".join(out[header:]):
            code = code.replace("use crate::{Result, unsupported};", "use crate::Result;", 1)
        return code


def generate(family: str) -> None:
    sources = sorted(SNAPSHOTS.glob(f"{family}-*.json"))
    if not sources:
        raise SystemExit(f"No {family} snapshots in {SNAPSHOTS}")
    snapshots = [json.loads(path.read_text(encoding="utf-8")) for path in sources]
    roots = {s["instances"][0]["class"] for s in snapshots}
    if len(roots) != 1:
        raise SystemExit(f"{family} snapshots have different root classes: {sorted(roots)}")
    generator = Generator(family, snapshots)
    root = generator.class_type(roots.pop())
    code = generator.render(root, [f"snapshots/{path.name}" for path in sources])
    GENERATED.mkdir(parents=True, exist_ok=True)
    path = GENERATED / f"{family}.rs"
    path.write_text(code, encoding="utf-8", newline="\n")
    print(f"Wrote {path.relative_to(ROOT)}: {len(generator.types)} types from {len(sources)} snapshots")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot", help="trace a checkpoint into a JSON snapshot")
    snap.add_argument("family")
    snap.add_argument("name", help="topology name, such as decompress")
    snap.add_argument("checkpoint", type=Path)
    gen = commands.add_parser("generate", help="write Rust from a family's snapshots")
    gen.add_argument("family")
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.family, args.name, args.checkpoint)
    else:
        generate(args.family)


if __name__ == "__main__":
    main()
