mod m1_backend;
mod m2_model;
mod m3_kv_verify;
mod m4_learning;
mod m5_eval;
mod m6_fsm_regressions;
mod m7_live_improvement;
mod m8_wave_chain;
mod m9_debug_slice_holdout;
mod m10_shell_daemon;
mod m11_audit_fixes;
#[cfg(feature = "rocm")]
mod m12_rocm_smoke;
mod m13_loader_tokenizer_sampler;
mod m14_fsm_audit_wave2;
mod m15_agent_ergonomics;
mod m16_q4_quant;
