use crate::{
    Error,
    texture::{Decoded, Encoding},
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    path::PathBuf,
};

/// Where a kit's files come from: their bytes by kit-relative path (`manifest.json`,
/// `attachments/<sha256>.json`, `scenes/<key>/<variant>.gltf`, `resources/<sha256>.ktx2`). The
/// crate itself opens no files: a native consumer reads a directory ([`Dir`]), a browser hands
/// over what its page fetched (a map of path to bytes; [`Kit::descriptor_paths`] and
/// [`Kit::files_of`] say what to fetch).
///
/// [`Kit::descriptor_paths`]: crate::Kit::descriptor_paths
/// [`Kit::files_of`]: crate::Kit::files_of
pub trait Files {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error>;

    /// The KTX2 map `path` already transcoded to `encoding`, for a page that ran
    /// [`texture::transcode`](crate::texture::transcode) in a worker: the
    /// [`Loader`](crate::Loader) then does no Basis work for it and does not read its file.
    /// `None` (the default) has the loader read and decode it. A `Files` that wraps another
    /// passes this on too.
    fn decoded(&self, path: &str, encoding: Encoding) -> Option<Decoded> {
        let _ = (path, encoding);
        None
    }
}

/// A kit's directory on disk, as asset-tooling's release tar unpacks.
#[derive(Clone, Debug)]
pub struct Dir(pub PathBuf);

impl Files for Dir {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        let file = self.0.join(path);
        std::fs::read(&file)
            .map(Cow::Owned)
            .map_err(|e| Error::new(path, format!("{e} ({})", file.display())))
    }
}

impl Files for HashMap<String, Vec<u8>> {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        self.get(path)
            .map(|b| Cow::Borrowed(b.as_slice()))
            .ok_or_else(|| Error::new(path, "not among the kit's files"))
    }
}

impl Files for BTreeMap<String, Vec<u8>> {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        self.get(path)
            .map(|b| Cow::Borrowed(b.as_slice()))
            .ok_or_else(|| Error::new(path, "not among the kit's files"))
    }
}

/// Files from a function of the path: what a page hands over as it fetched them, or any other
/// source; `None` for a file it does not have.
#[derive(Clone, Copy, Debug)]
pub struct FromFn<F>(pub F);

impl<F: Fn(&str) -> Option<Vec<u8>>> Files for FromFn<F> {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        (self.0)(path)
            .map(Cow::Owned)
            .ok_or_else(|| Error::new(path, "not among the kit's files"))
    }
}

impl<T: Files + ?Sized> Files for &T {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        (**self).read(path)
    }

    fn decoded(&self, path: &str, encoding: Encoding) -> Option<Decoded> {
        (**self).decoded(path, encoding)
    }
}

impl<T: Files + ?Sized> Files for Box<T> {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        (**self).read(path)
    }

    fn decoded(&self, path: &str, encoding: Encoding) -> Option<Decoded> {
        (**self).decoded(path, encoding)
    }
}

/// `base`'s directory joined with the relative `uri`, kit-relative; an error for a URI that
/// leaves the kit or embeds its data.
pub(crate) fn resolve(base: &str, uri: &str) -> Result<String, Error> {
    if uri.starts_with("data:") || uri.contains("://") {
        return Err(Error::new(
            base,
            "embedded and remote URIs are not read: kits reference their files",
        ));
    }
    let mut parts: Vec<&str> = base.split('/').collect();
    parts.pop();
    for part in uri.split('/') {
        match part {
            ".." => {
                if parts.pop().is_none() {
                    return Err(Error::new(base, format!("{uri} leaves the kit")));
                }
            }
            "." | "" => {}
            p => parts.push(p),
        }
    }
    Ok(parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::resolve;

    #[test]
    fn uris_resolve_within_the_kit() {
        assert_eq!(
            resolve("scenes/a/default.gltf", "../../resources/x.bin").unwrap(),
            "resources/x.bin"
        );
        assert_eq!(
            resolve("scenes/a/default.gltf", "lod1.bin").unwrap(),
            "scenes/a/lod1.bin"
        );
        assert!(resolve("scenes/a/default.gltf", "../../../etc/passwd").is_err());
        assert!(
            resolve(
                "scenes/a/default.gltf",
                "data:application/octet-stream;base64,"
            )
            .is_err()
        );
    }
}
