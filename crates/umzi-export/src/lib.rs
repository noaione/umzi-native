//! Convert PyTorch and SafeTensors checkpoints into `.ummodel` packages.

use std::io::Write;
use std::path::Path;

use sha2::{Digest, Sha256};
use umzi_common::inspect::{PackageModelInfo, inspect_model};

pub mod checkpoint;
mod figsr;
mod gaterv2;
mod gaterv3;
mod generated;
mod mosr;
mod moesr;
mod gfisrv2;
pub mod nn;
pub mod package;
mod smosr;

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("{0}")]
    Checkpoint(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, ExportError>;

/// A family's exported sections, without the checkpoint digest (section 4).
pub(crate) struct Model {
    pub family: u32,
    pub schema: u32,
    pub sections: Vec<(u32, Vec<u8>)>,
}

type Exporter = fn(&checkpoint::State) -> Result<Model>;

/// Native families: the Resselt architecture name, the top-level checkpoint
/// module that identifies the family, and its exporter.
const FAMILIES: [(&str, &str, Exporter); 11] = [
    ("gaterv3", "gater_encode", gaterv3::export),
    ("smosr", "blocks_1", smosr::export),
    ("mosr", "gblocks", mosr::export),
const FAMILIES: [(&str, &str, Exporter); 11] = [
    ("gaterv3", "gater_encode", gaterv3::export),
    ("figsr", "gfisr_body_half", figsr::export),
const FAMILIES: [(&str, &str, Exporter); 11] = [
    ("gaterv2", "encode", gaterv2::export),
    ("gaterv3", "gater_encode", gaterv3::export),
const FAMILIES: [(&str, &str, Exporter); 11] = [
    ("gaterv3", "gater_encode", gaterv3::export),
    ("moesr", "blocks", moesr::export),
const FAMILIES: [(&str, &str, Exporter); 11] = [
    ("gaterv3", "gater_encode", gaterv3::export),
    ("gfisrv2", "gfisr_body", gfisrv2::export),
];

pub(crate) fn unsupported(message: impl Into<String>) -> ExportError {
    ExportError::Unsupported(message.into())
}

/// Export a SafeTensors or PyTorch checkpoint to an Umzi model package.
/// `kernel` can assert the detected native family.
pub fn export_model(
    checkpoint: &Path,
    output: &Path,
    kernel: Option<&str>,
) -> Result<PackageModelInfo> {
    let destination = std::path::absolute(output)?;
    if !destination
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ummodel"))
    {
        return Err(ExportError::Unsupported(
            "The output filename must end in .ummodel".into(),
        ));
    }
    if !checkpoint.is_file() {
        return Err(ExportError::Checkpoint(format!(
            "Checkpoint not found: {}",
            checkpoint.display()
        )));
    }
    let digest = Sha256::digest(std::fs::read(checkpoint)?);
    let state = checkpoint::load(checkpoint)?;
    let roots: std::collections::BTreeSet<&str> = state
        .keys()
        .map(|name| name.split('.').next().unwrap_or(name))
        .collect();
    let Some(&(family, _, export)) = FAMILIES.iter().find(|(_, root, _)| roots.contains(root))
    else {
        return Err(ExportError::Unsupported(format!(
            "No native packer supports the checkpoint in {}. Available: {}",
            checkpoint.display(),
            FAMILIES.map(|(name, _, _)| name).join(", ")
        )));
    };
    if let Some(kernel) = kernel
        && !kernel.eq_ignore_ascii_case(family)
    {
        return Err(ExportError::Unsupported(format!(
            "Requested native kernel {kernel:?}, but detected {family:?}"
        )));
    }
    let mut model = export(&state).map_err(|e| {
        ExportError::Unsupported(format!(
            "The {family} packer cannot export the checkpoint in {}: {e}",
            checkpoint.display()
        ))
    })?;
    model.sections.push((4, digest.to_vec()));
    let sections: Vec<(u32, &[u8])> = model
        .sections
        .iter()
        .map(|(kind, bytes)| (*kind, bytes.as_slice()))
        .collect();
    let package = package::write_package(model.family, model.schema, &sections)?;

    let parent = destination.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(&package)?;
    file.flush()?;
    let info = inspect_model(file.path()).map_err(|e| ExportError::Unsupported(e.to_string()))?;
    if !info.supported() {
        return Err(ExportError::Unsupported(format!(
            "Exported package failed validation: {}",
            info.problems.join("; ")
        )));
    }
    file.persist(&destination)
        .map_err(|e| ExportError::Io(e.error))?;
    inspect_model(&destination).map_err(|e| ExportError::Unsupported(e.to_string()))
}
