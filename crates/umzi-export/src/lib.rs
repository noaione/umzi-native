//! Convert PyTorch and SafeTensors checkpoints into `.ummodel` packages.

use std::io::Write;
use std::path::Path;

use sha2::{Digest, Sha256};
use umzi_common::inspect::{PackageModelInfo, inspect_model};

pub mod checkpoint;
mod gaterv3;
mod generated;
pub mod nn;
pub mod package;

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
    let family = "gaterv3";
    if let Some(kernel) = kernel
        && !kernel.eq_ignore_ascii_case(family)
    {
        return Err(ExportError::Unsupported(format!(
            "Requested native kernel {kernel:?}, but detected {family:?}"
        )));
    }
    let sections = gaterv3::export(&state).map_err(|e| {
        ExportError::Unsupported(format!(
            "No native packer supports the checkpoint in {}: {e}",
            checkpoint.display()
        ))
    })?;
    let package = package::write_package(
        gaterv3::FAMILY,
        gaterv3::SCHEMA,
        &[
            (1, &sections.architecture),
            (2, &sections.schedule),
            (3, &sections.weights),
            (4, digest.as_slice()),
        ],
    )?;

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
