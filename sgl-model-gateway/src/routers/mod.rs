//! Router implementations

use std::fmt::Debug;

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use crate::protocols::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    rerank::RerankRequest,
    responses::{ResponsesGetParams, ResponsesRequest},
};

pub mod conversations;
pub mod error;
pub mod factory;
pub mod grpc;
pub mod header_utils;
pub mod http;
pub mod mcp_utils;
pub mod mesh;
pub mod openai;
pub mod parse;
pub mod persistence_utils;
pub mod router_manager;
pub mod streaming_utils;
pub mod tokenize;

pub use factory::RouterFactory;
// Re-export HTTP routers for convenience
pub use http::{pd_router, pd_types, router};

/// Keep SRT extensions beside the upstream schema, retaining its validation.
/// Only explicit message indices are retained; message content has one owner.
#[derive(Clone)]
pub struct ExtendedChatRequest {
    pub request: ChatCompletionRequest,
    pub extensions: serde_json::Map<String, serde_json::Value>,
    pub message_indices: Vec<(usize, serde_json::Value)>,
}

impl ExtendedChatRequest {
    pub fn has_extensions(&self) -> bool {
        !self.extensions.is_empty() || !self.message_indices.is_empty()
    }

    fn has_context(&self) -> bool {
        !self.message_indices.is_empty()
            || self.extensions.keys().any(|key| {
                matches!(
                    key.as_str(),
                    "drop_message" | "drop_rule" | "reposition" | "insert"
                )
            })
    }
}

impl<'de> serde::Deserialize<'de> for ExtendedChatRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Fields {
            #[serde(flatten)]
            request: ChatCompletionRequest,
            #[serde(flatten)]
            extensions: serde_json::Map<String, serde_json::Value>,
        }

        // Intercept only messages, then move their values into the original
        // protocol deserializer. Other fields keep the native streaming path.
        struct Capture<'a, M> {
            inner: M,
            indices: &'a mut Vec<(usize, serde_json::Value)>,
            messages: bool,
        }
        impl<'de, M: serde::de::MapAccess<'de>> serde::de::MapAccess<'de> for Capture<'_, M> {
            type Error = M::Error;

            fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                use serde::de::IntoDeserializer;
                let Some(key) = self.inner.next_key::<String>()? else {
                    return Ok(None);
                };
                self.messages = key == "messages";
                seed.deserialize(key.into_deserializer()).map(Some)
            }

            fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                if !self.messages {
                    return self.inner.next_value_seed(seed);
                }
                let mut value = self.inner.next_value::<serde_json::Value>()?;
                if let Some(messages) = value.as_array_mut() {
                    for (offset, message) in messages.iter_mut().enumerate() {
                        if let Some(index) = message.as_object_mut().and_then(|m| m.remove("index"))
                        {
                            // Preserve even invalid values for SRT's format validator.
                            self.indices.push((offset, index));
                        }
                    }
                }
                seed.deserialize(value).map_err(serde::de::Error::custom)
            }
        }
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ExtendedChatRequest;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a chat completion request")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                map: M,
            ) -> Result<Self::Value, M::Error> {
                let mut message_indices = Vec::new();
                let fields = <Fields as serde::Deserialize>::deserialize(
                    serde::de::value::MapAccessDeserializer::new(Capture {
                        inner: map,
                        indices: &mut message_indices,
                        messages: false,
                    }),
                )?;
                Ok(ExtendedChatRequest {
                    request: fields.request,
                    extensions: fields.extensions,
                    message_indices,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

impl serde::Serialize for ExtendedChatRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Fields<'a> {
            #[serde(flatten)]
            request: &'a ChatCompletionRequest,
            #[serde(flatten)]
            extensions: &'a serde_json::Map<String, serde_json::Value>,
        }
        let fields = Fields {
            request: &self.request,
            extensions: &self.extensions,
        };
        if self.message_indices.is_empty() {
            return serde::Serialize::serialize(&fields, serializer);
        }
        let mut value = serde_json::to_value(fields).map_err(serde::ser::Error::custom)?;
        let messages = value["messages"]
            .as_array_mut()
            .ok_or_else(|| serde::ser::Error::custom("chat messages must be an array"))?;
        for (offset, index) in &self.message_indices {
            let message = messages
                .get_mut(*offset)
                .and_then(serde_json::Value::as_object_mut)
                .ok_or_else(|| {
                    serde::ser::Error::custom("message index metadata is out of bounds")
                })?;
            message.insert("index".into(), index.clone());
        }
        serde::Serialize::serialize(&value, serializer)
    }
}

impl crate::protocols::validated::Normalizable for ExtendedChatRequest {
    fn normalize(&mut self) {
        crate::protocols::validated::Normalizable::normalize(&mut self.request);
        self.extensions.retain(|key, _| {
            matches!(
                key.as_str(),
                "drop_message" | "drop_rule" | "reposition" | "insert" | "return_meta_info"
            )
        });
    }
}

impl validator::Validate for ExtendedChatRequest {
    fn validate(&self) -> Result<(), validator::ValidationErrors> {
        validator::Validate::validate(&self.request)
    }
}

impl crate::protocols::common::GenerationRequest for ExtendedChatRequest {
    fn is_stream(&self) -> bool {
        self.request.stream
    }
    fn get_model(&self) -> Option<&str> {
        Some(&self.request.model)
    }
    fn extract_text_for_routing(&self) -> String {
        crate::protocols::common::GenerationRequest::extract_text_for_routing(&self.request)
    }
}

/// Core trait for all router implementations
///
/// This trait provides a unified interface for routing requests,
/// regardless of whether it's a regular router or PD router.
#[async_trait]
pub trait RouterTrait: Send + Sync + Debug {
    /// Get a reference to self as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Route a health generate request
    async fn health_generate(&self, _req: Request<Body>) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Health generate not implemented",
        )
            .into_response()
    }

    /// Get server information
    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Server info not implemented").into_response()
    }

    /// Get available models
    async fn get_models(&self, _req: Request<Body>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Get models not implemented").into_response()
    }

    /// Get model information
    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Get model info not implemented",
        )
            .into_response()
    }

    /// Route a generate request
    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Generate endpoint not implemented",
        )
            .into_response()
    }

    /// Route a chat completion request
    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response;

    /// Optional SRT fields use the same routing/dispatch pipeline. Backends
    /// without an implementation must reject features instead of losing them.
    async fn route_chat_with_extensions(
        &self,
        headers: Option<&HeaderMap>,
        body: &ExtendedChatRequest,
        model_id: Option<&str>,
    ) -> Response {
        if body.has_context() {
            return error::bad_request(
                "unsupported_context",
                "This router does not support Context operations or message indices",
            );
        }
        self.route_chat(headers, &body.request, model_id).await
    }

    /// Route a completion request
    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Completion endpoint not implemented",
        )
            .into_response()
    }

    /// Route a responses request
    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses endpoint not implemented",
        )
            .into_response()
    }

    /// Retrieve a stored/background response by id
    async fn get_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _params: &ResponsesGetParams,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Get response not implemented").into_response()
    }

    /// Cancel a background response by id
    async fn cancel_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Cancel response not implemented",
        )
            .into_response()
    }

    /// Delete a response by id
    async fn delete_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses delete endpoint not implemented",
        )
            .into_response()
    }

    /// List input items of a response by id
    async fn list_response_input_items(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses list input items endpoint not implemented",
        )
            .into_response()
    }

    /// Route embedding requests (OpenAI-compatible /v1/embeddings)
    async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &EmbeddingRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Embeddings not implemented").into_response()
    }

    /// Route classification requests (OpenAI-compatible /v1/classify)
    async fn route_classify(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ClassifyRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Classify not implemented").into_response()
    }

    /// Route rerank requests
    async fn route_rerank(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &RerankRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Rerank not implemented").into_response()
    }

    /// Get router type name
    fn router_type(&self) -> &'static str;

    /// Check if this is a PD router
    fn is_pd_mode(&self) -> bool {
        self.router_type() == "pd"
    }
}
