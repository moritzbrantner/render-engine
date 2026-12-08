/// What went wrong reading a kit, and the kit-relative file it concerns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// The kit-relative path (or `key variant`) the error is about.
    pub path: String,
    pub message: String,
}

impl Error {
    pub(crate) fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

impl std::error::Error for Error {}
