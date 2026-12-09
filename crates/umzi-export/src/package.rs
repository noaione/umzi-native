//! Write the shared `.ummodel` container, as the Python `write_package` does.

use sha2::{Digest, Sha256};
use umzi_common::package::{HEADER_SIZE, MAGIC, MAX_SECTIONS, SECTION_ENTRY_SIZE, VERSION};

use crate::{ExportError, Result};

/// Sections are written in ascending ID order.
pub fn write_package(family: u32, schema: u32, sections: &[(u32, &[u8])]) -> Result<Vec<u8>> {
    let mut sections = sections.to_vec();
    sections.sort_by_key(|(id, _)| *id);
    if family < 1
        || schema < 1
        || sections.is_empty()
        || sections.len() > MAX_SECTIONS as usize
        || sections.iter().any(|(id, _)| *id < 1)
        || sections.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(ExportError::Unsupported(
            "Invalid Umzi model family, schema, or section IDs".into(),
        ));
    }
    let mut offset = (HEADER_SIZE + sections.len() * SECTION_ENTRY_SIZE) as u64;
    let mut table = Vec::with_capacity(sections.len() * SECTION_ENTRY_SIZE);
    for (id, content) in &sections {
        if content.is_empty() {
            return Err(ExportError::Unsupported(format!(
                "Empty model section {id}"
            )));
        }
        table.extend(id.to_le_bytes());
        table.extend(0u32.to_le_bytes());
        table.extend(offset.to_le_bytes());
        table.extend((content.len() as u64).to_le_bytes());
        offset += content.len() as u64;
    }
    let mut prefix = Vec::with_capacity(32);
    prefix.extend(MAGIC);
    for value in [VERSION, family, schema, sections.len() as u32] {
        prefix.extend(value.to_le_bytes());
    }
    prefix.extend(offset.to_le_bytes());

    let mut digest = Sha256::new();
    digest.update(&prefix);
    digest.update(&table);
    let mut file = Vec::with_capacity(offset as usize);
    file.extend(&prefix);
    file.extend([0; 32]);
    file.extend(&table);
    for (_, content) in &sections {
        digest.update(content);
        file.extend(*content);
    }
    file[prefix.len()..prefix.len() + 32].copy_from_slice(&digest.finalize());
    Ok(file)
}

#[cfg(test)]
mod tests {
    use umzi_common::ModelPackage;

    use super::*;

    #[test]
    fn package_reads_back() {
        let bytes = write_package(1, 1, &[(3, b"weights"), (1, b"arch")]).unwrap();
        let package = ModelPackage::from_bytes(bytes).unwrap();
        assert_eq!(package.section(1), b"arch");
        assert_eq!(package.section(3), b"weights");
        assert!(write_package(1, 1, &[(1, b"")]).is_err());
        assert!(write_package(1, 1, &[(1, b"a"), (1, b"b")]).is_err());
    }
}
