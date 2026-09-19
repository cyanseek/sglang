// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Cache selection within one engine group. Prefix I/O is shared across bucket
//! attempts; candidate filtering, pressure and admission are evaluated per pick.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use sgl_kv_indexer::{PrefixIndex, PrefixIndexError, PrefixOutcome};
use tokio::sync::{Mutex, OnceCell};

use crate::config::AffinityConfig;
use crate::policies::admission::{compare_cache_candidates, queue_gate_admits, FreshLoadLookup};
use crate::policies::prefix_provider::RadixTreePrefixProvider;
use crate::policies::{CacheCandidate, CacheCandidateProposal, ExternalPrefixSignal};
use crate::state::kv_events::{compute_block_hashes, compute_block_hashes_bigram, BlockSizeOracle};
use crate::state::load_monitor::engine_load::{EngineLoadSnapshot, EngineLoadTable};
use crate::workers::Worker;

use super::admission::{AdmissionConfig, AdmissionContext, Decision, EngineAdmission};
use super::power_of_two::PowerOfTwoPolicy;
use super::{Pick, PickError, PickRequest, Policy, Rejection, Stage};

/// Share one source across groups using the same index and hashing namespace.
/// Remote clients retain their configured timeout and in-flight query bound.
pub enum CacheSource {
    Local(RadixTreePrefixProvider),
    Remote {
        index: Arc<dyn PrefixIndex>,
        block_size: Arc<BlockSizeOracle>,
    },
}

impl fmt::Debug for CacheSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Local(_) => "CacheSource::Local",
            Self::Remote { .. } => "CacheSource::Remote",
        })
    }
}

impl CacheSource {
    async fn lookup(
        &self,
        tokens: Option<&[u32]>,
    ) -> Result<Option<Arc<ExternalPrefixSignal>>, PickError> {
        let Some(tokens) = tokens else {
            return Ok(None);
        };
        let (index, oracle) = match self {
            Self::Local(provider) => {
                return Ok(provider.match_request_tokens(tokens).map(Arc::new))
            }
            Self::Remote { index, block_size } => (index, block_size),
        };
        let Some(size) = oracle.get() else {
            return Ok(None);
        };
        let hashes = if oracle.is_bigram() {
            compute_block_hashes_bigram(tokens, size as usize)
        } else {
            compute_block_hashes(tokens, size as usize)
        };
        let query_blocks = hashes.len();
        if query_blocks == 0 {
            return Ok(None);
        }
        let outcome = match index.match_prefix(hashes).await {
            Ok(outcome) => outcome,
            Err(PrefixIndexError::Rejected(code)) => {
                return Err(PickError::InvalidSignal(format!(
                    "KV Indexer rejected the query: {code}"
                )))
            }
            Err(error) => {
                tracing::warn!(%error, "KV Indexer unavailable; using cache policy fallback");
                return Ok(None);
            }
        };
        Ok(Some(Arc::new(ExternalPrefixSignal {
            outcome,
            query_blocks,
        })))
    }
}

struct MemoEntry {
    source: Arc<CacheSource>,
    lookup: Arc<OnceCell<Option<Arc<ExternalPrefixSignal>>>>,
}

/// Create once for a prepared request, never reuse for another prompt/model.
/// Source identity keeps independent index namespaces from sharing an answer.
#[derive(Default)]
pub struct PrefixMemo {
    entries: Mutex<Vec<MemoEntry>>,
}

impl fmt::Debug for PrefixMemo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixMemo")
    }
}

impl PrefixMemo {
    async fn lookup(
        &self,
        source: &Arc<CacheSource>,
        tokens: Option<&[u32]>,
    ) -> Result<Option<Arc<ExternalPrefixSignal>>, PickError> {
        let cell = {
            let mut entries = self.entries.lock().await;
            match entries
                .iter()
                .find(|entry| Arc::ptr_eq(&entry.source, source))
            {
                Some(entry) => Arc::clone(&entry.lookup),
                None => {
                    let lookup = Arc::new(OnceCell::new());
                    entries.push(MemoEntry {
                        source: Arc::clone(source),
                        lookup: Arc::clone(&lookup),
                    });
                    lookup
                }
            }
        };
        cell.get_or_try_init(|| source.lookup(tokens))
            .await
            .cloned()
    }
}

#[derive(Debug)]
pub struct CacheAwarePolicy {
    source: Arc<CacheSource>,
    engine_load: Arc<EngineLoadTable>,
    config: AffinityConfig,
    pub admission: Arc<dyn EngineAdmission>,
    /// The owner checks fallback admission too. Defaults to power-of-two.
    pub fallback: Arc<dyn Policy>,
}

impl CacheAwarePolicy {
    pub fn new(
        source: Arc<CacheSource>,
        engine_load: Arc<EngineLoadTable>,
        config: AffinityConfig,
    ) -> Result<Self, PickError> {
        if config.cache_candidate_min_workers == 0
            || config.cache_candidate_min_workers > config.cache_candidate_max_workers
            || !config.cache_candidate_ratio.is_finite()
            || !(0.0..=1.0).contains(&config.cache_candidate_ratio)
            || config
                .cache_affinity_min_match_ratio
                .is_some_and(|ratio| !ratio.is_finite() || !(0.0..=1.0).contains(&ratio))
            || !config.pressure_rel_threshold.is_finite()
            || config.pressure_rel_threshold <= 1.0
            || config
                .pressure_abs_threshold_ms
                .is_some_and(|ms| !ms.is_finite() || ms < 0.0)
            || config
                .saturation_queue_floor
                .is_some_and(|floor| config.worker_queue_limit.is_none_or(|limit| floor > limit))
        {
            return Err(PickError::InvalidConfiguration(
                "invalid cache thresholds, candidate bounds, pressure guard or saturation floor"
                    .into(),
            ));
        }
        Ok(Self {
            source,
            fallback: Arc::new(PowerOfTwoPolicy::new(Arc::clone(&engine_load))),
            engine_load,
            config,
            admission: Arc::new(AdmissionConfig::default()),
        })
    }

    fn candidates(
        &self,
        engines: &[Arc<Worker>],
        request: &PickRequest<'_>,
        signal: Option<&ExternalPrefixSignal>,
        load: &EngineLoadSnapshot,
    ) -> CacheCandidateProposal {
        let mut candidates = Vec::new();
        if let Some(ExternalPrefixSignal {
            outcome: PrefixOutcome::Matched { matches, .. },
            query_blocks,
        }) = signal.filter(|s| s.query_blocks > 0)
        {
            // The routing identity is the exact registered URL, never worker_id.
            // Merge duplicate addresses using their deepest reported prefix.
            let mut depths = HashMap::<&str, u32>::new();
            for entry in matches {
                depths
                    .entry(&entry.address)
                    .and_modify(|depth| *depth = (*depth).max(entry.matched_prefix_blocks))
                    .or_insert(entry.matched_prefix_blocks);
            }
            for engine in engines {
                let blocks = depths
                    .get(engine.url.as_str())
                    .copied()
                    .unwrap_or(0)
                    .min(u32::try_from(*query_blocks).unwrap_or(u32::MAX));
                let matched = ((u128::from(request.input_tokens) * u128::from(blocks))
                    / *query_blocks as u128) as u64;
                if blocks == 0
                    || self
                        .config
                        .cache_affinity_min_matched_tokens
                        .is_some_and(|minimum| matched < minimum)
                    || self
                        .config
                        .cache_affinity_min_match_ratio
                        .is_some_and(|minimum| {
                            request.input_tokens == 0
                                || matched as f64 / (request.input_tokens as f64) < minimum
                        })
                {
                    continue;
                }
                candidates.push(CacheCandidate {
                    worker: Arc::clone(engine),
                    matched_prefix_tokens: matched,
                    uncached_tokens: request.input_tokens.saturating_sub(matched),
                    matched_prefix_blocks: blocks,
                    candidate_range_id: request.bucket.into(),
                    max_pending_prefill_tokens: None,
                });
            }
        }
        let proportional =
            (self.config.cache_candidate_ratio * engines.len() as f64).ceil() as usize;
        let limit = engines
            .len()
            .min(self.config.cache_candidate_max_workers)
            .min(self.config.cache_candidate_min_workers.max(proportional));
        let loads = FreshLoadLookup::new(Some(load), candidates.iter().map(|c| &c.worker));
        // Pairwise pressure can use different units depending on telemetry
        // coverage. Use bounded tournaments, not a sort requiring transitivity.
        for i in 0..limit.min(candidates.len()) {
            let best = (i..candidates.len())
                .min_by(|&left, &right| {
                    let (left, right) = (&candidates[left], &candidates[right]);
                    right
                        .matched_prefix_tokens
                        .cmp(&left.matched_prefix_tokens)
                        .then_with(|| loads.compare_prefill_pressure(&left.worker, &right.worker))
                        .then_with(|| left.worker.id.0.cmp(&right.worker.id.0))
                })
                .expect("nonempty candidate suffix");
            candidates.swap(i, best);
        }
        candidates.truncate(limit);
        CacheCandidateProposal {
            candidates,
            cache_switch_margin_tokens: self.config.cache_switch_margin_tokens,
            enable_pressure_guard: self.config.pressure_guard,
            pressure_abs_threshold_tokens: self.config.pressure_abs_threshold_tokens,
            pressure_abs_threshold_ms: self.config.pressure_abs_threshold_ms,
            pressure_rel_threshold: self.config.pressure_rel_threshold,
            worker_queue_limit: self.config.worker_queue_limit,
            saturation_queue_floor: self.config.saturation_queue_floor,
        }
    }

    fn check(
        &self,
        engine: &Worker,
        request: &PickRequest<'_>,
        load: &EngineLoadSnapshot,
        uncached_tokens: Option<u64>,
    ) -> Result<Decision, PickError> {
        let mut context = AdmissionContext::new(engine, request, load);
        if let Some(tokens) = uncached_tokens {
            context = context.with_uncached_tokens(tokens);
        }
        self.admission.check(&context)
    }

    fn resolve(
        &self,
        proposal: &CacheCandidateProposal,
        engines: &[Arc<Worker>],
        request: &PickRequest<'_>,
        load: &EngineLoadSnapshot,
    ) -> Result<Option<Pick>, PickError> {
        let gate =
            |engine: &Worker| queue_gate_admits(load, engine, self.config.worker_queue_limit);
        let (mut evaluated, gated): (Vec<_>, Vec<_>) =
            proposal.candidates.iter().partition(|c| gate(&c.worker));
        let saturated = evaluated.is_empty()
            && !gated.is_empty()
            && engines.iter().all(|engine| !gate(engine))
            && self.config.saturation_queue_floor.is_none();
        if saturated {
            evaluated.extend(gated.iter().copied());
        }
        let loads = FreshLoadLookup::new(Some(load), evaluated.iter().map(|c| &c.worker));
        let mut rejections = Vec::new();
        let mut admitted = Vec::new();
        for candidate in evaluated {
            match self.check(
                &candidate.worker,
                request,
                load,
                Some(candidate.uncached_tokens),
            )? {
                Decision::Allow => admitted.push(candidate),
                Decision::Reject(reason) => rejections.push(Rejection {
                    engine: candidate.worker.id.clone(),
                    reason,
                }),
            }
        }
        if let Some(mut winner) = admitted.iter().copied().min_by_key(|c| c.uncached_tokens) {
            let ceiling = winner
                .uncached_tokens
                .saturating_add(self.config.cache_switch_margin_tokens);
            for candidate in admitted {
                if candidate.uncached_tokens <= ceiling
                    && compare_cache_candidates(
                        winner,
                        candidate,
                        proposal,
                        &loads,
                        self.config.pressure_guard,
                    )
                    .is_gt()
                {
                    winner = candidate;
                }
            }
            return Ok(Some(Pick {
                engine: Arc::clone(&winner.worker),
                reason: if saturated {
                    "saturation_pin"
                } else {
                    "cache_candidate"
                },
            }));
        }
        if self.config.saturation_queue_floor.is_some_and(|floor| {
            !load.any_fresh_queue_below(engines.iter().map(|e| e.url.as_str()), floor)
        }) {
            let loads = FreshLoadLookup::new(Some(load), gated.iter().map(|c| &c.worker));
            let mut pinned: Option<&CacheCandidate> = None;
            for candidate in gated {
                match self.check(
                    &candidate.worker,
                    request,
                    load,
                    Some(candidate.uncached_tokens),
                )? {
                    Decision::Reject(reason) => rejections.push(Rejection {
                        engine: candidate.worker.id.clone(),
                        reason,
                    }),
                    Decision::Allow => {
                        if pinned.is_none_or(|winner| {
                            loads
                                .compare_prefill_pressure(&candidate.worker, &winner.worker)
                                .then_with(|| candidate.worker.id.0.cmp(&winner.worker.id.0))
                                == Ordering::Less
                        }) {
                            pinned = Some(candidate);
                        }
                    }
                }
            }
            if let Some(winner) = pinned {
                return Ok(Some(Pick {
                    engine: Arc::clone(&winner.worker),
                    reason: "saturation_pin",
                }));
            }
        }
        // A hard rejection advances to the next bucket, never to cold fallback.
        if !rejections.is_empty() {
            return Err(PickError::NoAdmissibleEngine(rejections));
        }
        Ok(None)
    }
}

impl Policy for CacheAwarePolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            if request.stage == Stage::Decode {
                return Err(PickError::InvalidConfiguration(
                    "cache-aware selection requires a plain or prefill group".into(),
                ));
            }
            let signal = match request.prefix {
                Some(memo) => memo.lookup(&self.source, request.token_ids).await?,
                None => self.source.lookup(request.token_ids).await?,
            };
            // Read load after remote I/O and retain this observation for admission.
            let load = self.engine_load.capture_snapshot(Instant::now());
            let proposal = self.candidates(engines, request, signal.as_deref(), &load);
            if let Some(pick) = self.resolve(&proposal, engines, request, &load)? {
                return Ok(pick);
            }
            let unqueued: Vec<_> = engines
                .iter()
                .filter(|engine| queue_gate_admits(&load, engine, self.config.worker_queue_limit))
                .cloned()
                .collect();
            let pool = if unqueued.is_empty() {
                engines
            } else {
                &unqueued
            };
            let mut pick = self.pick_fallback(pool, request).await?;
            if !pool.iter().any(|engine| Arc::ptr_eq(engine, &pick.engine)) {
                return Err(PickError::OutsideCandidates(pick.engine.id.clone()));
            }
            if let Decision::Reject(reason) = self.check(&pick.engine, request, &load, None)? {
                return Err(PickError::AdmissionRejected(Rejection {
                    engine: pick.engine.id.clone(),
                    reason,
                }));
            }
            pick.reason = "no_cache_candidate";
            Ok(pick)
        })
    }

    fn fallback(&self) -> Option<&dyn Policy> {
        Some(self.fallback.as_ref())
    }
}
