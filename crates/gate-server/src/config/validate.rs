//! Per-section configuration validation and typed errors.
use super::{BackendConfig, Config, MIN_QUEUE_TICK_MS};
use std::collections::BTreeSet;
use std::fmt;

/// Why a configuration could not be parsed or failed validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Parse(String),
    Secret(String),
    Invalid(Vec<String>),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Parse(message) | ConfigError::Secret(message) => {
                formatter.write_str(message)
            }
            ConfigError::Invalid(problems) => formatter.write_str(&problems.join("; ")),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut problems = Vec::new();
        let backends = self.effective_backends();
        self.validate_clients(&mut problems);
        self.validate_auth(&mut problems);
        self.validate_classes(&mut problems);
        self.validate_backends(&backends, &mut problems);
        self.validate_admission(&mut problems);
        self.validate_observe(&mut problems);
        self.validate_queue(&mut problems);
        self.validate_kv(&backends, &mut problems);
        self.validate_switcher(&mut problems);
        if problems.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Invalid(problems))
        }
    }

    fn validate_clients(&self, problems: &mut Vec<String>) {
        if !self.classes.contains_key(&self.clients.default_class) {
            problems.push(format!(
                "clients.default_class {:?} is not a configured class",
                self.clients.default_class
            ));
        }
        for rule in &self.clients.rules {
            if rule.name.trim().is_empty() {
                problems.push("every client rule needs a name".into());
            }
            if let Some(class) = &rule.class
                && !self.classes.contains_key(class)
            {
                problems.push(format!(
                    "client rule {:?} names unknown class {class:?}",
                    rule.name
                ));
            }
            if rule.cidrs.is_empty() && rule.hosts.is_empty() && rule.header.is_none() {
                problems.push(format!("client rule {:?} matches nothing", rule.name));
            }
        }
        if self.clients.resolve_interval.0.as_millis() < 100 {
            problems.push("clients.resolve_interval must be at least 100 ms".into());
        }
    }

    fn validate_auth(&self, problems: &mut Vec<String>) {
        for key in &self.auth.keys {
            if key.client.trim().is_empty() {
                problems.push("every API key needs a client name".into());
            }
            if let Some(class) = &key.class
                && !self.classes.contains_key(class)
            {
                problems.push(format!(
                    "API key of {:?} names unknown class {class:?}",
                    key.client
                ));
            }
        }
        if self.auth.required && self.auth.keys.is_empty() {
            problems.push("auth.required needs at least one key in auth.keys".into());
        }
    }

    fn validate_classes(&self, problems: &mut Vec<String>) {
        for (name, class) in &self.classes {
            if !(class.weight > 0.0 && class.weight.is_finite()) {
                problems.push(format!("class {name:?} needs a positive weight"));
            }
            if let (Some(default), Some(max)) = (class.default_generation, class.max_generation)
                && default > max
            {
                problems.push(format!(
                    "class {name:?}: default_generation cannot exceed max_generation"
                ));
            }
        }
        // Classes are numbered in 16 bits.
        if self.classes.len() > usize::from(u16::MAX) {
            problems.push("too many classes".into());
        }
    }

    fn validate_backends(&self, backends: &[BackendConfig], problems: &mut Vec<String>) {
        let mut names = BTreeSet::new();
        let mut directories = BTreeSet::new();
        for backend in backends {
            if !(backend.url.starts_with("http://") || backend.url.starts_with("https://")) {
                problems.push(format!(
                    "backend {:?}: url must be an http:// or https:// URL",
                    backend.name
                ));
            }
            if !names.insert(backend.name.clone()) {
                problems.push(format!("backend name {:?} is used twice", backend.name));
            }
            if backend
                .api_key
                .as_ref()
                .is_some_and(|key| key.reveal().is_none())
            {
                problems.push(format!(
                    "backend {:?}: api_key is sent to the server, so give the key itself or env:VAR, not a digest",
                    backend.name
                ));
            }
            // Compared as the filesystem resolves them: two spellings of one
            // directory are one directory.
            if let Some(directory) = &backend.snapshots
                && !directories
                    .insert(std::fs::canonicalize(directory).unwrap_or_else(|_| directory.clone()))
            {
                problems.push(format!(
                    "snapshot directory {} is shared by two backends; each server needs its own",
                    directory.display()
                ));
            }
        }
        if let Some(model) = &self.server.default_model
            && !backends
                .iter()
                .any(|backend| &backend.model == model || backend.aliases.contains(model))
        {
            problems.push(format!(
                "server.default_model {model:?} is not the model of any backend"
            ));
        }
        if self.server.health_interval.0.as_millis() < 10 {
            problems.push("server.health_interval must be at least 10 ms".into());
        }
        // Backends are numbered in 16 bits.
        if backends.len() > usize::from(u16::MAX) {
            problems.push("too many backends".into());
        }
    }

    fn validate_admission(&self, problems: &mut Vec<String>) {
        let admission = &self.admission;
        if admission.prefix_block == 0 {
            problems.push("admission.prefix_block must be at least 1".into());
        }
        if admission.bytes_per_token.is_nan() || admission.bytes_per_token <= 0.0 {
            problems.push("admission.bytes_per_token must be positive".into());
        }
        if admission.max_generation > 0 && admission.default_generation > admission.max_generation {
            problems
                .push("admission.default_generation cannot exceed admission.max_generation".into());
        }
        if admission.min_generation > admission.default_generation {
            problems
                .push("admission.min_generation cannot exceed admission.default_generation".into());
        }
    }

    fn validate_observe(&self, problems: &mut Vec<String>) {
        let prefix = self.observe.path_prefix.trim_end_matches('/');
        if !prefix.starts_with('/')
            || prefix.contains("//")
            || prefix
                .chars()
                .any(|c| c.is_whitespace() || matches!(c, '{' | '}' | '*' | '?'))
        {
            problems.push(format!(
                "observe.path_prefix {:?} must be a path like /gate",
                self.observe.path_prefix
            ));
        }
    }

    fn validate_queue(&self, problems: &mut Vec<String>) {
        for (name, weight) in [
            ("queue.input_weight", self.queue.input_weight),
            ("queue.output_weight", self.queue.output_weight),
        ] {
            if !(weight.is_finite() && weight >= 0.0) {
                problems.push(format!("{name} must be a number of at least 0"));
            }
        }
        if let Some(weight) = self.queue.cached_input_weight
            && !(weight.is_finite() && weight >= 0.0)
        {
            problems.push("queue.cached_input_weight must be a number of at least 0".into());
        }
        if !(self.queue.input_weight > 0.0 || self.queue.output_weight > 0.0) {
            problems.push("queue.input_weight and queue.output_weight cannot both be 0".into());
        }
        if self.queue.tick.0.as_millis() < u128::from(MIN_QUEUE_TICK_MS) {
            problems.push(format!(
                "queue.tick must be at least {MIN_QUEUE_TICK_MS} ms"
            ));
        }
    }

    fn validate_kv(&self, backends: &[BackendConfig], problems: &mut Vec<String>) {
        if self.kv.capacity > 0 && self.kv.margin >= self.kv.capacity {
            problems.push("kv.margin must be smaller than kv.capacity".into());
        }
        for backend in backends {
            if let (Some(capacity), margin) =
                (backend.capacity, backend.margin.unwrap_or(self.kv.margin))
                && capacity > 0
                && margin >= capacity
            {
                problems.push(format!(
                    "backend {:?}: margin must be smaller than capacity",
                    backend.name
                ));
            }
        }
    }

    fn validate_switcher(&self, problems: &mut Vec<String>) {
        let Some(switcher) = &self.switcher else {
            return;
        };
        if !(switcher.url.starts_with("http://") || switcher.url.starts_with("https://")) {
            problems.push("switcher.url must be an http:// or https:// URL".into());
        }
        if switcher
            .token
            .as_ref()
            .is_some_and(|token| token.reveal().is_none())
        {
            problems.push(
                "switcher.token is sent to the switcher, so give the token itself or env:VAR, not a digest"
                    .into(),
            );
        }
        if switcher.timeout.0.is_zero() {
            problems.push("switcher.timeout must be greater than 0".into());
        }
        if switcher.status_timeout.0.is_zero() {
            problems.push("switcher.status_timeout must be greater than 0".into());
        }
        if switcher
            .drain_timeout
            .is_some_and(|timeout| timeout.0.is_zero())
        {
            problems.push("switcher.drain_timeout must be greater than 0".into());
        }
        if switcher.ready_timeout.0.is_zero() {
            problems.push("switcher.ready_timeout must be greater than 0".into());
        }
        let mut seen = BTreeSet::new();
        for model in &switcher.models {
            let id = model.id.trim();
            if id.is_empty() {
                problems.push("every switcher model needs a non-empty id".into());
                continue;
            }
            if !seen.insert(id.to_ascii_lowercase()) {
                problems.push(format!("switcher model name {:?} is used twice", model.id));
            }
            for alias in &model.aliases {
                let trimmed = alias.trim();
                if trimmed.is_empty() {
                    problems.push(format!("switcher model {:?} has an empty alias", model.id));
                    continue;
                }
                if !seen.insert(trimmed.to_ascii_lowercase()) {
                    problems.push(format!(
                        "switcher alias {:?} on model {:?} collides with another model or alias",
                        alias, model.id
                    ));
                }
            }
            if let Some(bpt) = model.bytes_per_token
                && (!bpt.is_finite() || bpt <= 0.0)
            {
                problems.push(format!(
                    "switcher model {:?}: bytes_per_token must be positive",
                    model.id
                ));
            }
            if let Some(capacity) = model.capacity
                && capacity > 0
            {
                let margin = model.margin.unwrap_or(self.kv.margin);
                if margin >= capacity {
                    problems.push(format!(
                        "switcher model {:?}: margin must be smaller than capacity",
                        model.id
                    ));
                }
            }
        }
    }
}
