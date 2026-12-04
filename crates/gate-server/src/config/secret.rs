//! API key parsing and constant-time comparison.
use super::ConfigError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

/// A key, given as `"plain-text"`, `"sha256:<hex digest>"`, or `"env:VAR"`
/// (read from the environment). Only its SHA-256 digest is kept.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret {
    digest: [u8; 32],
    /// The key itself when it is needed (to send upstream) and was given.
    plain: Option<String>,
}

impl Secret {
    pub fn new(key: &str) -> Self {
        Self {
            digest: Sha256::digest(key.as_bytes()).into(),
            plain: Some(key.to_owned()),
        }
    }

    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        if let Some(hex) = text.strip_prefix("sha256:") {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|index| u8::from_str_radix(hex.get(index..index + 2).unwrap_or("zz"), 16))
                .collect::<Result<_, _>>()
                .map_err(|_| ConfigError::Secret(format!("invalid sha256 digest {hex:?}")))?;
            let digest: [u8; 32] = bytes
                .try_into()
                .map_err(|_| ConfigError::Secret("a sha256 digest has 64 hex digits".to_owned()))?;
            return Ok(Self {
                digest,
                plain: None,
            });
        }
        if let Some(variable) = text.strip_prefix("env:") {
            let value = std::env::var(variable).map_err(|_| {
                ConfigError::Secret(format!("environment variable {variable} is not set"))
            })?;
            return Ok(Self::new(&value));
        }
        if text.is_empty() {
            return Err(ConfigError::Secret("a key cannot be empty".into()));
        }
        Ok(Self::new(text))
    }

    /// Whether `presented` is this key, compared in constant time.
    pub fn matches(&self, presented: &str) -> bool {
        let digest: [u8; 32] = Sha256::digest(presented.as_bytes()).into();
        digest
            .iter()
            .zip(self.digest.iter())
            .fold(0u8, |difference, (left, right)| difference | (left ^ right))
            == 0
    }

    /// The key itself, when it was given rather than its digest.
    pub fn reveal(&self) -> Option<&str> {
        self.plain.as_deref()
    }

    fn hex(&self) -> String {
        self.digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Secret(sha256:{}…)", &self.hex()[..8])
    }
}

impl<'de> Deserialize<'de> for Secret {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Secret::parse(&text).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Secret {
    /// Keys are never printed back, only their digests.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("sha256:{}", self.hex()))
    }
}
