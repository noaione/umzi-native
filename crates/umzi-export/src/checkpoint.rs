//! Read a checkpoint's tensors into a name-keyed state dictionary, as the
//! Python exporter's `_read_checkpoint` does.

use std::collections::BTreeMap;
use std::path::Path;

use candle_core::{Device, Tensor};

use crate::{ExportError, Result};

pub(crate) const FORMATS: [&str; 4] = ["safetensors", "pth", "pt", "ckpt"];
/// Wrapper keys that hold the state dictionary, tried in this order.
const WRAPPERS: [&str; 6] = [
    "state_dict",
    "model",
    "params",
    "net",
    "params_ema",
    "params-ema",
];

pub type State = BTreeMap<String, Tensor>;

pub fn load(path: &Path) -> Result<State> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !FORMATS.contains(&extension.as_str()) {
        return Err(ExportError::Checkpoint(format!(
            "Unsupported checkpoint extension {extension:?}. Expected .safetensors, .pth, .pt, .ckpt"
        )));
    }
    let tensors: Vec<(String, Tensor)> = if extension == "safetensors" {
        candle_core::safetensors::load(path, &Device::Cpu)
            .map_err(|e| {
                ExportError::Checkpoint(format!(
                    "Cannot read a SafeTensors checkpoint from {}: {e}",
                    path.display()
                ))
            })?
            .into_iter()
            .collect()
    } else {
        read_pth(path)?
    };

    let mut state = State::new();
    for (key, value) in tensors {
        let name = key.strip_prefix("module.").unwrap_or(&key);
        let name = name.strip_prefix("netG.").unwrap_or(name).to_string();
        if state.contains_key(&name) {
            return Err(ExportError::Checkpoint(format!(
                "Duplicate checkpoint tensor {name:?} in {}",
                path.display()
            )));
        }
        state.insert(name, value);
    }
    if state.is_empty() {
        return Err(ExportError::Checkpoint(format!(
            "No tensors found in checkpoint {}",
            path.display()
        )));
    }
    Ok(state)
}

fn read_pth(path: &Path) -> Result<Vec<(String, Tensor)>> {
    let unreadable = |e: candle_core::Error| {
        ExportError::Checkpoint(format!(
            "Cannot read a PyTorch tensor state dictionary from {}: {e}",
            path.display()
        ))
    };
    for key in WRAPPERS {
        // A missing wrapper key is an error from candle; move on to the next one.
        if let Ok(tensors) = candle_core::pickle::read_all_with_key(path, Some(key))
            && !tensors.is_empty()
        {
            return Ok(tensors);
        }
    }
    candle_core::pickle::read_all(path).map_err(unreadable)
}
