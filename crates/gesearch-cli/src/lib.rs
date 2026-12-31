//! `geSearch` (`gesearch` / `gesearchd`, `gestalt-search`): Pure-Rust zero-LLM gestalt hybrid
//! code & episodic memory search library, CLI, and warm Unix-socket daemon.

pub mod cards;
pub mod cli;
pub mod daemon;
pub mod engine;
pub mod models;
