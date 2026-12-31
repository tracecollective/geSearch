//! Transparent Reciprocal Rank Fusion (RRF) with per-leg provenance and per-file diversity cap.

use std::collections::{BTreeMap, HashMap};

use crate::traits::{FusedHit, Lane, LaneMask, ScoredDoc};

/// One named retrieval leg and its weight in RRF fusion.
#[derive(Debug, Clone, Copy)]
pub struct LegInput<'a> {
    pub name: &'a str,
    pub weight: f32,
    pub hits: &'a [ScoredDoc],
}

/// Fuse multiple ranked retrieval legs using weighted Reciprocal Rank Fusion:
/// `score(d) = sum_leg weight_leg / (rrf_k + rank_leg(d))` (1-indexed ranks).
///
/// Records every contributing leg's 1-indexed rank in `hit.why` for transparent
/// agent-ergonomic `--json` provenance.
pub fn rrf_fuse(legs: &[LegInput<'_>], rrf_k: f32, top_k: usize) -> Vec<FusedHit> {
    let mut scores: HashMap<u32, f32> = HashMap::new();
    let mut provenance: HashMap<u32, BTreeMap<String, usize>> = HashMap::new();

    for leg in legs {
        for (idx, hit) in leg.hits.iter().enumerate() {
            let rank = idx + 1;
            let contrib = leg.weight / (rrf_k + rank as f32);
            *scores.entry(hit.doc_id).or_insert(0.0) += contrib;
            provenance
                .entry(hit.doc_id)
                .or_default()
                .insert(leg.name.to_string(), rank);
        }
    }

    let mut out: Vec<FusedHit> = scores
        .into_iter()
        .map(|(doc_id, score)| FusedHit {
            doc_id,
            score,
            why: provenance.remove(&doc_id).unwrap_or_default(),
        })
        .collect();

    out.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out.truncate(top_k);
    out
}

/// Apply a per-file diversity cap (e.g. `max_per_file = 2`) while preserving score order.
pub fn cap_per_file<'a, F>(
    hits: Vec<FusedHit>,
    max_per_file: usize,
    top_k: usize,
    mut relpath_of: F,
) -> Vec<FusedHit>
where
    F: FnMut(u32) -> &'a str,
{
    if max_per_file == 0 {
        return hits.into_iter().take(top_k).collect();
    }
    let mut counts: HashMap<&'a str, usize> = HashMap::new();
    let mut kept = Vec::with_capacity(top_k.min(hits.len()));
    for hit in hits {
        let rel = relpath_of(hit.doc_id);
        let c = counts.entry(rel).or_insert(0);
        if *c < max_per_file {
            *c += 1;
            kept.push(hit);
            if kept.len() >= top_k {
                break;
            }
        }
    }
    kept
}

/// Returns true for auxiliary mock, fixture, stub, fake, snapshot, or i18n/locale paths
/// that should rank below primary implementation files during mixed-lane search.
pub fn is_low_priority_aux_path(relpath: &str) -> bool {
    let lower = relpath.to_ascii_lowercase();
    for seg in lower.split('/') {
        if matches!(
            seg,
            "mock"
                | "mocks"
                | "__mocks__"
                | "fixture"
                | "fixtures"
                | "__fixtures__"
                | "stub"
                | "stubs"
                | "fake"
                | "fakes"
                | "i18n"
                | "l10n"
                | "locale"
                | "locales"
                | "translations"
                | "testdata"
                | "snapshots"
                | "__snapshots__"
        ) {
            return true;
        }
    }
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    let stem = file_name.split('.').next().unwrap_or(file_name);
    file_name == "conftest.py"
        || file_name.contains(".mock.")
        || file_name.contains(".fixture.")
        || file_name.contains(".stub.")
        || file_name.contains(".fake.")
        || stem.starts_with("mock_")
        || stem.starts_with("fake_")
        || stem.starts_with("stub_")
        || stem.starts_with("fixture_")
        || stem.ends_with("_mock")
        || stem.ends_with("_mocks")
        || stem.ends_with("_fake")
        || stem.ends_with("_stub")
        || stem.ends_with("_fixture")
        || stem.ends_with("_fixtures")
}

/// Implementation-over-test/mock default ranking multiplier.
///
/// When `Lane::Code` is included in `lane_mask` (e.g. `--lane all` or `--lane code,test`),
/// down-weights test, mock, fixture, i18n, and lab/script chunks slightly so primary
/// implementation files surface first in top-4 cards. When `Lane::Code` is excluded
/// (e.g. explicit `--lane test`), returns `1.0` so test queries are unaffected.
#[inline]
pub fn path_prior_multiplier(relpath: &str, lane: Lane, lane_mask: LaneMask) -> f32 {
    if !lane_mask.allows_u8(Lane::Code as u8) {
        return 1.0;
    }
    if is_low_priority_aux_path(relpath) {
        return 0.72;
    }
    match lane {
        Lane::Code => 1.0,
        Lane::Docs => 0.95,
        Lane::Lab => 0.85,
        Lane::Test => 0.75,
        Lane::Trace => 0.80,
    }
}

/// Apply a positive ranking multiplier monotonically to a score (preserving sign ordering).
#[inline]
pub fn apply_prior_multiplier(score: f32, mult: f32) -> f32 {
    if mult == 1.0 {
        score
    } else if score >= 0.0 {
        score * mult
    } else {
        score / mult
    }
}
