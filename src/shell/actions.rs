//! Imperative Shell contract for OS, Web Search, Browser, and Custom action plugins.

use crate::verify::actions::{ActionObservation, ActionPolicy, ActionRequest};

/// Edge executor trait implemented by future OS, Web Search, Browser, or Custom plugins.
pub trait ActionExecutor {
    fn execute(&self, req: &ActionRequest) -> Result<ActionObservation, String>;
}

/// Safe default executor rejecting all actions until explicitly wired and policy-enabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct DisabledExecutor;

impl ActionExecutor for DisabledExecutor {
    fn execute(&self, req: &ActionRequest) -> Result<ActionObservation, String> {
        Err(format!(
            "ActionExecutor disabled: refusing to execute {req:?}."
        ))
    }
}

/// Validates `req` against `policy` in the pure core before invoking `executor` at the edge.
pub fn execute_with_policy<E: ActionExecutor + ?Sized>(
    policy: &ActionPolicy,
    executor: &E,
    req: &ActionRequest,
) -> Result<ActionObservation, String> {
    policy.validate(req)?;
    let mut obs = executor.execute(req)?;
    if obs.output.len() > policy.max_observation_bytes {
        let mut end = policy.max_observation_bytes;
        while !obs.output.is_char_boundary(end) {
            end -= 1;
        }
        obs.output.truncate(end);
        obs.truncated = true;
    }
    if let Some(bin) = &mut obs.binary_payload {
        if bin.len() > policy.max_observation_bytes {
            bin.truncate(policy.max_observation_bytes);
            obs.truncated = true;
        }
    }
    Ok(obs)
}
