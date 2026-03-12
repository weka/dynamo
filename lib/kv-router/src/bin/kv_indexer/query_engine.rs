// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use anyhow::Result;
use dynamo_runtime::stream;

use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
};

use dynamo_kv_router::indexer::{IndexerQueryRequest, IndexerQueryResponse};

use super::registry::WorkerRegistry;

/// AsyncEngine that serves indexer queries over the request plane.
///
/// When a frontend sends an `IndexerQueryRequest` (block hashes), this engine
/// finds the appropriate indexer in the registry and returns overlap scores.
pub struct IndexerQueryEngine {
    pub registry: Arc<WorkerRegistry>,
}

#[async_trait]
impl AsyncEngine<SingleIn<IndexerQueryRequest>, ManyOut<IndexerQueryResponse>, anyhow::Error>
    for IndexerQueryEngine
{
    async fn generate(
        &self,
        request: SingleIn<IndexerQueryRequest>,
    ) -> Result<ManyOut<IndexerQueryResponse>> {
        let (req, ctx) = request.into_parts();

        let response = match self.registry.find_matches_any(req.block_hashes).await {
            Ok(scores) => IndexerQueryResponse::Scores(scores),
            Err(e) => IndexerQueryResponse::Error(e.to_string()),
        };

        let resp_stream = stream::iter(vec![response]);
        Ok(ResponseStream::new(Box::pin(resp_stream), ctx.context()))
    }
}
