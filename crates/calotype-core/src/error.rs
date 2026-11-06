use std::fmt;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("graph error: {0}")]
    Graph(String),
    #[error("render error: {0}")]
    Render(String),
    #[error("analysis error: {0}")]
    Analysis(String),
    #[error("decode error: {0}")]
    Decode(String),
    #[error("decode limit exceeded: {0}")]
    DecodeLimit(String),
    #[error("unsupported input format: {0}")]
    UnsupportedFormat(String),
    #[error("unsupported input color profile: {0}")]
    UnsupportedProfile(String),
    #[error("LUT error: {0}")]
    Lut(String),
    #[error("mask resource error: {0}")]
    Mask(String),
    #[error("unsupported GPU capability: {0}")]
    Capability(String),
    #[error("image is too large for the current GPU: {0}")]
    ImageTooLarge(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn graph(message: impl fmt::Display) -> Self {
        Self::Graph(message.to_string())
    }

    pub(crate) fn render(message: impl fmt::Display) -> Self {
        Self::Render(message.to_string())
    }

    pub(crate) fn analysis(message: impl fmt::Display) -> Self {
        Self::Analysis(message.to_string())
    }

    pub(crate) fn decode(message: impl fmt::Display) -> Self {
        Self::Decode(message.to_string())
    }

    pub(crate) fn decode_limit(message: impl fmt::Display) -> Self {
        Self::DecodeLimit(message.to_string())
    }

    pub(crate) fn unsupported_format(message: impl fmt::Display) -> Self {
        Self::UnsupportedFormat(message.to_string())
    }

    pub(crate) fn unsupported_profile(message: impl fmt::Display) -> Self {
        Self::UnsupportedProfile(message.to_string())
    }

    pub(crate) fn lut(message: impl fmt::Display) -> Self {
        Self::Lut(message.to_string())
    }

    pub(crate) fn mask(message: impl fmt::Display) -> Self {
        Self::Mask(message.to_string())
    }

    pub(crate) fn capability(message: impl fmt::Display) -> Self {
        Self::Capability(message.to_string())
    }

    pub(crate) fn image_too_large(message: impl fmt::Display) -> Self {
        Self::ImageTooLarge(message.to_string())
    }
}
