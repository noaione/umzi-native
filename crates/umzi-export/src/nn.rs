//! Runtime support for the generated model code: values that flow through a
//! traced forward, the state-dictionary loader, and the torch.nn leaf modules.

use std::collections::BTreeSet;
use std::ops::Deref;

use candle_core::Tensor;

use crate::checkpoint::State;
use crate::{ExportError, Result, unsupported};

/// A module setting recorded by the snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Attr {
    None,
    Bool(bool),
    Ints(&'static [i64]),
    Float(f64),
    Str(&'static str),
}

pub type Attrs = &'static [(&'static str, Attr)];

/// One way to load a module, tried by [`Loader::one_of`].
pub type Alternative<'f, 'a, T> = &'f dyn Fn(&mut Loader<'a>) -> Result<T>;

pub fn find(attrs: Attrs, key: &str) -> Option<Attr> {
    attrs.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// A value in a traced forward. Integers are `None` when they depend on the
/// image size, which a package does not fix.
#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(Option<i64>),
    Float(f64),
    Str(&'static str),
    Ellipsis,
    List(Vec<Value>),
    Slice(Box<[Value; 3]>),
    Param(Tensor),
    /// A scheduled tensor.
    Tensor(i32),
    /// A family-specific pending value, such as a pixel shuffle that fuses into the next op.
    Deferred(usize),
}

impl Value {
    pub fn slice(parts: [Value; 3]) -> Self {
        Self::Slice(Box::new(parts))
    }
}

/// The only argument of a single-input module.
pub fn single(args: Vec<Value>) -> Result<Value> {
    let [value] = <[Value; 1]>::try_from(args)
        .map_err(|args| unsupported(format!("Expected one input, got {}", args.len())))?;
    Ok(value)
}

/// Lower a module's forward into a family's schedule builder `L`.
pub trait Forward<L> {
    fn forward(&self, b: &mut L, args: Vec<Value>) -> Result<Value>;
}

/// An `nn.Sequential` whose children share one type; its forward chains them.
#[derive(Debug)]
pub struct Seq<T>(pub Vec<T>);

impl<T> Deref for Seq<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<L, T: Forward<L>> Forward<L> for Seq<T> {
    fn forward(&self, b: &mut L, args: Vec<Value>) -> Result<Value> {
        let mut x = single(args)?;
        for module in &self.0 {
            x = module.forward(b, vec![x])?;
        }
        Ok(x)
    }
}

pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Builds modules from a state dictionary, tracking which tensors were used.
pub struct Loader<'a> {
    state: &'a State,
    ignored: fn(&str) -> bool,
    used: BTreeSet<String>,
}

impl<'a> Loader<'a> {
    /// `ignored` names checkpoint tensors the model does not own, such as flags.
    pub fn new(state: &'a State, ignored: fn(&str) -> bool) -> Self {
        Self {
            state,
            ignored,
            used: BTreeSet::new(),
        }
    }

    pub fn tensor(&mut self, prefix: &str, name: &str) -> Result<Tensor> {
        let key = join(prefix, name);
        let tensor = self
            .state
            .get(&key)
            .ok_or_else(|| unsupported(format!("Missing checkpoint tensor {key}")))?;
        self.used.insert(key);
        Ok(tensor.clone())
    }

    /// Names directly under `prefix`: `a` and `b` for tensors `p.a.x` and `p.b`.
    fn names(&self, prefix: &str) -> BTreeSet<&'a str> {
        let state: &'a State = self.state;
        state
            .keys()
            .filter(|key| !(self.ignored)(key))
            .filter_map(|key| {
                if prefix.is_empty() {
                    Some(key.as_str())
                } else {
                    key.strip_prefix(prefix)?.strip_prefix('.')
                }
            })
            .map(|rest| rest.split('.').next().unwrap_or(rest))
            .collect()
    }

    /// The checkpoint has exactly these names directly under `prefix`.
    pub fn expect_names(&self, prefix: &str, expected: &[&str]) -> Result<()> {
        self.expect_names_with(prefix, expected, &[])
    }

    /// The checkpoint has every `required` name directly under `prefix`, and
    /// no name besides those and the `optional` ones. A module without tensors,
    /// such as an `Identity` shortcut, is optional where its siblings have some.
    pub fn expect_names_with(
        &self,
        prefix: &str,
        required: &[&str],
        optional: &[&str],
    ) -> Result<()> {
        let found = self.names(prefix);
        if required.iter().all(|name| found.contains(name))
            && found
                .iter()
                .all(|name| required.contains(name) || optional.contains(name))
        {
            return Ok(());
        }
        Err(unsupported(format!(
            "Checkpoint tensors under {:?} are {found:?}, expected {required:?} and optionally {optional:?}",
            if prefix.is_empty() { "<root>" } else { prefix }
        )))
    }

    /// One past the highest numbered entry under `prefix`, or 0 for none.
    pub fn count(&self, prefix: &str) -> usize {
        self.names(prefix)
            .iter()
            .filter_map(|name| name.parse::<usize>().ok())
            .max()
            .map_or(0, |last| last + 1)
    }

    /// Load `prefix.0`, `prefix.1`, ... for as many entries as the checkpoint has.
    pub fn list<T>(
        &mut self,
        prefix: &str,
        load: impl Fn(&mut Self, &str) -> Result<T>,
    ) -> Result<Vec<T>> {
        let names = self.names(prefix);
        let count = names.len();
        if count == 0 || (0..count).any(|i| !names.contains(i.to_string().as_str())) {
            return Err(unsupported(format!(
                "Checkpoint entries under {prefix} are not numbered 0..n: {names:?}"
            )));
        }
        (0..count)
            .map(|i| load(self, &join(prefix, &i.to_string())))
            .collect()
    }

    /// Exactly one alternative must load; its used tensors are kept.
    pub fn one_of<T>(
        &mut self,
        prefix: &str,
        alternatives: &[Alternative<'_, 'a, T>],
    ) -> Result<T> {
        let before = self.used.clone();
        let mut loaded = Vec::new();
        let mut errors = Vec::new();
        for alternative in alternatives {
            self.used = before.clone();
            match alternative(self) {
                Ok(value) => loaded.push((value, self.used.clone())),
                Err(error) => errors.push(error.to_string()),
            }
        }
        errors.dedup();
        match loaded.len() {
            1 => {
                let (value, used) = loaded.remove(0);
                self.used = used;
                Ok(value)
            }
            0 => Err(unsupported(format!(
                "No known module layout matches {prefix:?}: {}",
                errors.join("; ")
            ))),
            _ => Err(unsupported(format!(
                "Several module layouts match {prefix:?}"
            ))),
        }
    }

    /// Every checkpoint tensor was used or ignored.
    pub fn finish(&self) -> Result<()> {
        let unused: Vec<&String> = self
            .state
            .keys()
            .filter(|key| !(self.ignored)(key) && !self.used.contains(*key))
            .collect();
        if unused.is_empty() {
            Ok(())
        } else {
            Err(unsupported(format!(
                "Unexpected checkpoint tensors: {unused:?}"
            )))
        }
    }
}

fn attr_error(path: &str, key: &str) -> ExportError {
    unsupported(format!("Module {path} has no {key} setting"))
}

/// Typed reads of a module's recorded settings.
pub trait Settings {
    fn path(&self) -> &str;
    fn attr(&self, key: &str) -> Option<Attr>;

    fn ints(&self, key: &str) -> Result<&'static [i64]> {
        match self.attr(key) {
            Some(Attr::Ints(values)) => Ok(values),
            _ => Err(attr_error(self.path(), key)),
        }
    }

    fn int(&self, key: &str) -> Result<i64> {
        match self.ints(key)? {
            [value] => Ok(*value),
            _ => Err(attr_error(self.path(), key)),
        }
    }

    fn float(&self, key: &str) -> Result<f64> {
        match self.attr(key) {
            Some(Attr::Float(value)) => Ok(value),
            _ => Err(attr_error(self.path(), key)),
        }
    }

    fn flag(&self, key: &str) -> Result<bool> {
        match self.attr(key) {
            Some(Attr::Bool(value)) => Ok(value),
            _ => Err(attr_error(self.path(), key)),
        }
    }

    fn text(&self, key: &str) -> Result<&'static str> {
        match self.attr(key) {
            Some(Attr::Str(value)) => Ok(value),
            _ => Err(attr_error(self.path(), key)),
        }
    }
}

#[derive(Debug)]
pub struct Conv2d {
    pub path: String,
    pub attrs: Attrs,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Conv2d {
    pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {
        let names = l.names(p);
        let bias = names.contains("bias");
        l.expect_names(
            p,
            if bias {
                &["bias", "weight"]
            } else {
                &["weight"]
            },
        )?;
        Ok(Self {
            path: p.to_string(),
            attrs,
            weight: l.tensor(p, "weight")?,
            bias: if bias {
                Some(l.tensor(p, "bias")?)
            } else {
                None
            },
        })
    }
}

impl Settings for Conv2d {
    fn path(&self) -> &str {
        &self.path
    }

    fn attr(&self, key: &str) -> Option<Attr> {
        find(self.attrs, key)
    }
}

/// torch.nn modules without tensors: only their settings are kept.
macro_rules! stateless {
    ($($name:ident),*) => {$(
        #[derive(Debug)]
        pub struct $name {
            pub path: String,
            pub attrs: Attrs,
        }

        impl $name {
            pub fn load(l: &mut Loader, p: &str, attrs: Attrs) -> Result<Self> {
                l.expect_names(p, &[])?;
                Ok(Self { path: p.to_string(), attrs })
            }
        }

        impl Settings for $name {
            fn path(&self) -> &str {
                &self.path
            }

            fn attr(&self, key: &str) -> Option<Attr> {
                find(self.attrs, key)
            }
        }
    )*};
}

stateless!(
    AdaptiveAvgPool2d,
    GELU,
    Identity,
    LeakyReLU,
    Mish,
    PixelShuffle,
    PixelUnshuffle,
    SiLU
);

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    fn state(names: &[&str]) -> State {
        names
            .iter()
            .map(|n| {
                (
                    n.to_string(),
                    Tensor::zeros(1, candle_core::DType::F32, &Device::Cpu).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn loader_reads_names_lists_and_leftovers() {
        let state = state(&["a.weight", "a.bias", "b.0.x", "b.1.x", "flag"]);
        let mut l = Loader::new(&state, |name| name == "flag");
        l.expect_names("", &["a", "b"]).unwrap();
        assert!(l.expect_names("", &["a"]).is_err());
        l.expect_names_with("", &["a"], &["b", "c"]).unwrap();
        assert!(l.expect_names_with("", &["a", "c"], &["b"]).is_err());
        let conv = Conv2d::load(&mut l, "a", &[]).unwrap();
        assert!(conv.bias.is_some());
        assert!(l.finish().is_err(), "b.* is not used yet");
        assert_eq!(l.count("b"), 2);
        assert!(Identity::load(&mut l, "b", &[]).is_err());
        let list = l.list("b", |l, p| l.tensor(p, "x")).unwrap();
        assert_eq!(list.len(), 2);
        l.finish().unwrap();
    }

    #[test]
    fn one_of_needs_exactly_one_match() {
        let state = state(&["a.x"]);
        let mut l = Loader::new(&state, |_| false);
        let ok: Alternative<'_, '_, u8> = &|l| l.tensor("a", "x").map(|_| 1);
        let missing: Alternative<'_, '_, u8> = &|l| l.tensor("a", "y").map(|_| 2);
        assert_eq!(l.one_of("a", &[missing, ok]).unwrap(), 1);
        assert!(l.one_of("a", &[ok, ok]).is_err());
        assert!(l.one_of("a", &[missing]).is_err());
    }
}
