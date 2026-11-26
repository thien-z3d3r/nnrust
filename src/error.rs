use std::fmt;

pub type Result<T> = std::result::Result<T, NnError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NnError {
    ShapeMismatch { expected: String, actual: String },
    InvalidArgument(String),
    EmptyInput,
    NotInitialized(String),
    Serialization(String),
    Io(String),
}

impl fmt::Display for NnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnError::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            NnError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            NnError::EmptyInput => write!(f, "input matrix or batch cannot be empty"),
            NnError::NotInitialized(msg) => write!(f, "state not initialized: {msg}"),
            NnError::Serialization(msg) => write!(f, "serialization error: {msg}"),
            NnError::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for NnError {}

impl From<std::io::Error> for NnError {
    fn from(err: std::io::Error) -> Self {
        NnError::Io(err.to_string())
    }
}
