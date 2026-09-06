// Package embeddedhttp exposes a deliberately small, embeddable HTTP surface
// around Bifrost core. It does not register Bifrost's UI, config, MCP, plugin,
// metrics, or background-job routes.
package embeddedhttp

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/providers/openai"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/valyala/fasthttp"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
)

const defaultMaxRequestBodyBytes = 16 << 20

type Protocol string

const (
	ProtocolOpenAI    Protocol = "openai"
	ProtocolAnthropic Protocol = "anthropic"
)

type Operation string

const (
	OperationChatCompletions Operation = "chat_completions"
	OperationResponses       Operation = "responses"
	OperationEmbeddings      Operation = "embeddings"
	OperationMessages        Operation = "messages"
	OperationCountTokens     Operation = "count_tokens"
)

type Outcome string

const (
	OutcomeSucceeded Outcome = "succeeded"
	OutcomeFailed    Outcome = "failed"
	OutcomeCancelled Outcome = "cancelled"
)

// Credential contains only the caller material required by the host's
// authentication callback. The gateway never persists it.
type Credential struct {
	Authorization    string
	AssistantContext string
}

// Identity is the authenticated FlashYun scope associated with one request.
type Identity struct {
	ScopeKind     string
	ScopeID       string
	CredentialID  string
	OwnerUserID   string
	AliasID       string
	AliasRevision int64
	Internal      bool
}

type Model struct {
	ID          string
	DisplayName string
	CreatedAt   time.Time
}

// Request describes the logical inference operation before provider routing.
type Request struct {
	Protocol            Protocol
	Operation           Operation
	Alias               string
	Stream              bool
	IdempotencyKey      string
	InputBytes          int64
	MaximumOutputTokens int64
}

// PreparedRequest is the host-authoritative routing and budget reservation.
type PreparedRequest struct {
	ReservationID string
	Provider      schemas.ModelProvider
	Model         string
	Fallbacks     []schemas.Fallback
	Keys          map[schemas.ModelProvider][]schemas.Key
	Runtimes      []RuntimeSpec
	ProviderKinds map[schemas.ModelProvider]schemas.ModelProvider
	ProviderIDs   map[schemas.ModelProvider]string
	terminal      *terminalState
	attemptIndex  int
	providerID    string
	requestID     string
	traceID       string
	parentSpanID  string
	protocol      Protocol
	operation     Operation
	alias         string
}

type terminalState struct {
	once    sync.Once
	err     error
	release func()
}

// Attempt is one content-free physical provider attempt associated with a
// host reservation. It is safe to persist and deliberately excludes protocol
// payloads, provider headers, endpoints, and raw error messages.
type Attempt struct {
	ReservationID string
	AttemptIndex  int
	Provider      schemas.ModelProvider
	ProviderID    string
	Model         string
	Outcome       Outcome
	Usage         *schemas.BifrostLLMUsage
	Latency       time.Duration
	ErrorCode     string
	RequestID     string
	TraceID       string
	Protocol      Protocol
	Operation     Operation
	Alias         string
}

// Settlement reports one terminal logical request. Provider-attempt telemetry
// remains a separate plugin concern so fallback attempts are not double billed.
type Settlement struct {
	ReservationID string
	AttemptIndex  int
	Provider      schemas.ModelProvider
	ProviderID    string
	Model         string
	Outcome       Outcome
	Usage         *schemas.BifrostLLMUsage
	// TimeToFirstToken is populated only for streaming requests after the first
	// provider chunk becomes available. A zero value means no sample exists.
	TimeToFirstToken time.Duration
	ErrorCode        string
	RequestID        string
	TraceID          string
	Protocol         Protocol
	Operation        Operation
	Alias            string
}

type correlation struct {
	requestID    string
	traceID      string
	parentSpanID string
}

type correlationContextKey struct{}

type Client interface {
	ChatCompletionRequest(*schemas.BifrostContext, *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError)
	ChatCompletionStreamRequest(*schemas.BifrostContext, *schemas.BifrostChatRequest) (chan *schemas.BifrostStreamChunk, *schemas.BifrostError)
	ResponsesRequest(*schemas.BifrostContext, *schemas.BifrostResponsesRequest) (*schemas.BifrostResponsesResponse, *schemas.BifrostError)
	ResponsesStreamRequest(*schemas.BifrostContext, *schemas.BifrostResponsesRequest) (chan *schemas.BifrostStreamChunk, *schemas.BifrostError)
	EmbeddingRequest(*schemas.BifrostContext, *schemas.BifrostEmbeddingRequest) (*schemas.BifrostEmbeddingResponse, *schemas.BifrostError)
}

type countTokensClient interface {
	CountTokensRequest(*schemas.BifrostContext, *schemas.BifrostResponsesRequest) (*schemas.BifrostCountTokensResponse, *schemas.BifrostError)
}

type Config struct {
	Client              Client
	Authenticate        func(context.Context, Credential) (Identity, error)
	Prepare             func(context.Context, Identity, Request) (PreparedRequest, error)
	EnsureRuntimes      func(context.Context, []RuntimeSpec) error
	AcquireRuntimes     func(context.Context, []RuntimeSpec) (func(), error)
	ListModels          func(context.Context, Identity) ([]Model, error)
	Ready               func(context.Context) error
	ObserveAttempt      func(context.Context, Attempt) error
	Settle              func(context.Context, Settlement) error
	MaxRequestBodyBytes int
}

type Gateway struct {
	config Config
}

func New(config Config) (*Gateway, error) {
	if config.MaxRequestBodyBytes < 0 {
		return nil, errors.New("max request body bytes must not be negative")
	}
	if config.MaxRequestBodyBytes == 0 {
		config.MaxRequestBodyBytes = defaultMaxRequestBodyBytes
	}
	return &Gateway{config: config}, nil
}

func (gateway *Gateway) Handler() fasthttp.RequestHandler {
	return gateway.handle
}

func (gateway *Gateway) handle(ctx *fasthttp.RequestCtx) {
	switch {
	case ctx.IsGet() && string(ctx.Path()) == "/health":
		if gateway.config.Ready == nil {
			writeError(ctx, fasthttp.StatusServiceUnavailable, "gateway_not_ready", "inference gateway is not ready")
			return
		}
		readyContext, cancel := context.WithTimeout(context.Context(ctx), time.Second)
		defer cancel()
		if err := gateway.config.Ready(readyContext); err != nil {
			writeError(ctx, fasthttp.StatusServiceUnavailable, "gateway_not_ready", "inference gateway is not ready")
			return
		}
		ctx.SetStatusCode(fasthttp.StatusNoContent)
	case ctx.IsGet() && string(ctx.Path()) == "/openai/v1/models":
		gateway.handleModels(ctx, ProtocolOpenAI)
	case ctx.IsGet() && string(ctx.Path()) == "/anthropic/v1/models":
		gateway.handleModels(ctx, ProtocolAnthropic)
	case ctx.IsPost() && string(ctx.Path()) == "/openai/v1/chat/completions":
		gateway.handleOpenAIChat(ctx)
	case ctx.IsPost() && string(ctx.Path()) == "/openai/v1/responses":
		gateway.handleOpenAIResponses(ctx)
	case ctx.IsPost() && string(ctx.Path()) == "/openai/v1/embeddings":
		gateway.handleOpenAIEmbeddings(ctx)
	case ctx.IsPost() && string(ctx.Path()) == "/anthropic/v1/messages":
		gateway.handleAnthropicMessages(ctx)
	case ctx.IsPost() && string(ctx.Path()) == "/anthropic/v1/messages/count_tokens":
		gateway.handleAnthropicCountTokens(ctx)
	default:
		writeError(ctx, fasthttp.StatusNotFound, "route_not_found", "route not found")
	}
}

func (gateway *Gateway) handleModels(ctx *fasthttp.RequestCtx, protocol Protocol) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	if gateway.config.ListModels == nil {
		writeError(ctx, fasthttp.StatusServiceUnavailable, "model_catalog_unavailable", "model catalog is unavailable")
		return
	}
	models, err := gateway.config.ListModels(requestContext, identity)
	if err != nil {
		writeError(ctx, fasthttp.StatusServiceUnavailable, "model_catalog_unavailable", "model catalog is unavailable")
		return
	}
	if protocol == ProtocolAnthropic {
		data := make([]map[string]any, 0, len(models))
		for _, model := range models {
			data = append(data, map[string]any{"id": model.ID, "type": "model", "display_name": model.DisplayName,
				"created_at": model.CreatedAt.UTC().Format(time.RFC3339)})
		}
		response := map[string]any{"data": data, "has_more": false, "first_id": nil, "last_id": nil}
		if len(models) > 0 {
			response["first_id"], response["last_id"] = models[0].ID, models[len(models)-1].ID
		}
		writeJSON(ctx, fasthttp.StatusOK, response)
		return
	}
	data := make([]map[string]any, 0, len(models))
	for _, model := range models {
		data = append(data, map[string]any{"id": model.ID, "object": "model", "created": model.CreatedAt.Unix(), "owned_by": "flashyun"})
	}
	writeJSON(ctx, fasthttp.StatusOK, map[string]any{"object": "list", "data": data})
}

func (gateway *Gateway) authenticate(ctx *fasthttp.RequestCtx) (context.Context, Identity, bool) {
	if len(ctx.PostBody()) > gateway.config.MaxRequestBodyBytes {
		writeError(ctx, fasthttp.StatusRequestEntityTooLarge, "request_too_large", "request body is too large")
		return nil, Identity{}, false
	}
	if gateway.config.Authenticate == nil {
		writeError(ctx, fasthttp.StatusServiceUnavailable, "gateway_not_ready", "inference gateway is not ready")
		return nil, Identity{}, false
	}

	authorization := strings.TrimSpace(string(ctx.Request.Header.Peek(fasthttp.HeaderAuthorization)))
	nativeAnthropicKey := strings.TrimSpace(string(ctx.Request.Header.Peek("x-api-key")))
	if nativeAnthropicKey != "" {
		if authorization != "" || !strings.HasPrefix(string(ctx.Path()), "/anthropic/") {
			writeError(ctx, fasthttp.StatusUnauthorized, "authentication_failed", "authentication failed")
			return nil, Identity{}, false
		}
		authorization = "Bearer " + nativeAnthropicKey
	}

	requestContext, requestCorrelation := correlatedContext(ctx)
	ctx.Response.Header.Set("X-Request-ID", requestCorrelation.requestID)
	identity, err := gateway.config.Authenticate(requestContext, Credential{
		Authorization:    authorization,
		AssistantContext: strings.TrimSpace(string(ctx.Request.Header.Peek("X-FlashYun-Assistant-Context"))),
	})
	if err != nil {
		writeError(ctx, fasthttp.StatusUnauthorized, "authentication_failed", "authentication failed")
		return nil, Identity{}, false
	}
	return requestContext, identity, true
}

func (gateway *Gateway) prepare(ctx *fasthttp.RequestCtx, requestContext context.Context, identity Identity, request Request) (PreparedRequest, bool) {
	if gateway.config.Client == nil || gateway.config.Prepare == nil {
		writeError(ctx, fasthttp.StatusServiceUnavailable, "gateway_not_ready", "inference gateway is not ready")
		return PreparedRequest{}, false
	}
	request.IdempotencyKey = string(ctx.Request.Header.Peek("Idempotency-Key"))
	request.InputBytes = int64(len(ctx.PostBody()))
	prepared, err := gateway.config.Prepare(requestContext, identity, request)
	if err != nil {
		writeError(ctx, fasthttp.StatusUnprocessableEntity, "request_rejected", "request cannot be processed")
		return PreparedRequest{}, false
	}
	if prepared.ReservationID == "" || prepared.Provider == "" || prepared.Model == "" {
		writeError(ctx, fasthttp.StatusServiceUnavailable, "routing_unavailable", "no model route is available")
		return PreparedRequest{}, false
	}
	prepared.terminal = &terminalState{}
	if requestCorrelation, ok := requestContext.Value(correlationContextKey{}).(correlation); ok {
		prepared.requestID = requestCorrelation.requestID
		prepared.traceID = requestCorrelation.traceID
		prepared.parentSpanID = requestCorrelation.parentSpanID
	}
	prepared.protocol = request.Protocol
	prepared.operation = request.Operation
	prepared.alias = request.Alias
	if gateway.config.AcquireRuntimes != nil {
		release, err := gateway.config.AcquireRuntimes(requestContext, prepared.Runtimes)
		if err != nil {
			failed := resolvedPrepared(nil, prepared)
			_ = gateway.settle(requestContext, failed, OutcomeFailed, nil, "provider_runtime_unavailable")
			writeError(ctx, fasthttp.StatusServiceUnavailable, "routing_unavailable", "no model route is available")
			return PreparedRequest{}, false
		}
		prepared.terminal.release = release
	} else if gateway.config.EnsureRuntimes != nil {
		if err := gateway.config.EnsureRuntimes(requestContext, prepared.Runtimes); err != nil {
			failed := resolvedPrepared(nil, prepared)
			_ = gateway.settle(requestContext, failed, OutcomeFailed, nil, "provider_runtime_unavailable")
			writeError(ctx, fasthttp.StatusServiceUnavailable, "routing_unavailable", "no model route is available")
			return PreparedRequest{}, false
		}
	}
	return prepared, true
}

type hostAttemptObserver struct {
	prepared PreparedRequest
	callback func(context.Context, Attempt) error
}

func (observer hostAttemptObserver) ObserveAttempt(ctx *schemas.BifrostContext, attempt schemas.AttemptObservation) error {
	if observer.callback == nil {
		return nil
	}
	outcome := OutcomeSucceeded
	if attempt.Outcome == "failed" {
		outcome = OutcomeFailed
	} else if attempt.Outcome == "cancelled" {
		outcome = OutcomeCancelled
	}
	provider, providerID := observer.prepared.resolveProvider(attempt.Provider, attempt.ProviderID)
	return observer.callback(ctx, Attempt{
		ReservationID: observer.prepared.ReservationID,
		AttemptIndex:  attempt.Index,
		Provider:      provider,
		ProviderID:    providerID,
		Model:         attempt.Model,
		Outcome:       outcome,
		Usage:         attempt.Usage,
		Latency:       attempt.Latency,
		ErrorCode:     attempt.ErrorCode,
		RequestID:     observer.prepared.requestID,
		TraceID:       observer.prepared.traceID,
		Protocol:      observer.prepared.protocol,
		Operation:     observer.prepared.operation,
		Alias:         observer.prepared.alias,
	})
}

func (gateway *Gateway) newBifrostContext(requestContext context.Context, prepared PreparedRequest) *schemas.BifrostContext {
	bifrostContext := schemas.NewBifrostContext(requestContext, schemas.NoDeadline)
	if prepared.requestID != "" {
		bifrostContext.SetValue(schemas.BifrostContextKeyRequestID, prepared.requestID)
	}
	if prepared.traceID != "" {
		bifrostContext.SetValue(schemas.BifrostContextKeyTraceID, prepared.traceID)
		bifrostContext.SetValue(schemas.BifrostContextKeyExportTraceID, prepared.traceID)
	}
	if prepared.parentSpanID != "" {
		bifrostContext.SetValue(schemas.BifrostContextKeyParentSpanID, prepared.parentSpanID)
	}
	bindRequestKeys(bifrostContext, prepared.Keys)
	if gateway.config.ObserveAttempt != nil {
		bifrostContext.SetValue(schemas.BifrostContextKeyAttemptObserver, hostAttemptObserver{
			prepared: prepared,
			callback: gateway.config.ObserveAttempt,
		})
	}
	return bifrostContext
}

func (gateway *Gateway) handleOpenAIChat(ctx *fasthttp.RequestCtx) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	var wireRequest openai.OpenAIChatRequest
	if err := json.Unmarshal(ctx.PostBody(), &wireRequest); err != nil || wireRequest.Model == "" {
		writeError(ctx, fasthttp.StatusBadRequest, "invalid_request", "request is invalid")
		return
	}
	stream := wireRequest.Stream != nil && *wireRequest.Stream
	var maximumOutputTokens int64
	if wireRequest.MaxCompletionTokens != nil {
		maximumOutputTokens = int64(*wireRequest.MaxCompletionTokens)
	} else if wireRequest.MaxTokens != nil {
		maximumOutputTokens = int64(*wireRequest.MaxTokens)
	}
	prepared, ok := gateway.prepare(ctx, requestContext, identity, Request{
		Protocol:            ProtocolOpenAI,
		Operation:           OperationChatCompletions,
		Alias:               wireRequest.Model,
		Stream:              stream,
		MaximumOutputTokens: maximumOutputTokens,
	})
	if !ok {
		return
	}

	providerContext := requestContext
	cancelProvider := func() {}
	if stream {
		providerContext, cancelProvider = context.WithCancel(requestContext)
	}
	bifrostContext := gateway.newBifrostContext(providerContext, prepared)
	bifrostRequest := wireRequest.ToBifrostChatRequest(bifrostContext)
	bifrostRequest.Provider = prepared.Provider
	bifrostRequest.Model = prepared.Model
	bifrostRequest.Fallbacks = prepared.Fallbacks

	if stream {
		gateway.handleOpenAIChatStream(ctx, bifrostContext, bifrostRequest, prepared, cancelProvider)
		return
	}

	response, bifrostErr := gateway.config.Client.ChatCompletionRequest(bifrostContext, bifrostRequest)
	if bifrostErr != nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if response == nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_response") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}

	if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeSucceeded, response.Usage, "") {
		return
	}
	writeJSON(ctx, fasthttp.StatusOK, response)
}

func (gateway *Gateway) handleOpenAIResponses(ctx *fasthttp.RequestCtx) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	var wireRequest openai.OpenAIResponsesRequest
	if err := json.Unmarshal(ctx.PostBody(), &wireRequest); err != nil || wireRequest.Model == "" {
		writeError(ctx, fasthttp.StatusBadRequest, "invalid_request", "request is invalid")
		return
	}
	stream := wireRequest.Stream != nil && *wireRequest.Stream
	prepared, ok := gateway.prepare(ctx, requestContext, identity, Request{
		Protocol: ProtocolOpenAI, Operation: OperationResponses, Alias: wireRequest.Model, Stream: stream,
		MaximumOutputTokens: int64Value(wireRequest.MaxOutputTokens),
	})
	if !ok {
		return
	}
	providerContext := requestContext
	cancelProvider := func() {}
	if stream {
		providerContext, cancelProvider = context.WithCancel(requestContext)
	}
	bifrostContext := gateway.newBifrostContext(providerContext, prepared)
	bifrostRequest := wireRequest.ToBifrostResponsesRequest(bifrostContext)
	bifrostRequest.Provider = prepared.Provider
	bifrostRequest.Model = prepared.Model
	bifrostRequest.Fallbacks = prepared.Fallbacks
	if stream {
		gateway.handleOpenAIResponsesStream(ctx, bifrostContext, bifrostRequest, prepared, cancelProvider)
		return
	}
	response, bifrostErr := gateway.config.Client.ResponsesRequest(bifrostContext, bifrostRequest)
	if bifrostErr != nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if response == nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_response") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}
	if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeSucceeded, response.Usage.ToBifrostLLMUsage(), "") {
		return
	}
	writeJSON(ctx, fasthttp.StatusOK, response.WithDefaults())
}

func (gateway *Gateway) handleOpenAIEmbeddings(ctx *fasthttp.RequestCtx) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	var wireRequest openai.OpenAIEmbeddingRequest
	if err := json.Unmarshal(ctx.PostBody(), &wireRequest); err != nil || wireRequest.Model == "" || wireRequest.Input == nil {
		writeError(ctx, fasthttp.StatusBadRequest, "invalid_request", "request is invalid")
		return
	}
	prepared, ok := gateway.prepare(ctx, requestContext, identity, Request{
		Protocol: ProtocolOpenAI, Operation: OperationEmbeddings, Alias: wireRequest.Model,
	})
	if !ok {
		return
	}
	bifrostContext := gateway.newBifrostContext(requestContext, prepared)
	bifrostRequest := wireRequest.ToBifrostEmbeddingRequest(bifrostContext)
	bifrostRequest.Provider = prepared.Provider
	bifrostRequest.Model = prepared.Model
	bifrostRequest.Fallbacks = prepared.Fallbacks
	response, bifrostErr := gateway.config.Client.EmbeddingRequest(bifrostContext, bifrostRequest)
	if bifrostErr != nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if response == nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_response") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}
	if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeSucceeded, response.Usage, "") {
		return
	}
	writeJSON(ctx, fasthttp.StatusOK, response)
}

func (gateway *Gateway) handleAnthropicMessages(ctx *fasthttp.RequestCtx) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	var wireRequest anthropic.AnthropicMessageRequest
	if err := json.Unmarshal(ctx.PostBody(), &wireRequest); err != nil || wireRequest.Model == "" {
		writeError(ctx, fasthttp.StatusBadRequest, "invalid_request", "request is invalid")
		return
	}
	stream := wireRequest.Stream != nil && *wireRequest.Stream
	prepared, ok := gateway.prepare(ctx, requestContext, identity, Request{
		Protocol: ProtocolAnthropic, Operation: OperationMessages, Alias: wireRequest.Model, Stream: stream,
		MaximumOutputTokens: int64(wireRequest.MaxTokens),
	})
	if !ok {
		return
	}
	providerContext := requestContext
	cancelProvider := func() {}
	if stream {
		providerContext, cancelProvider = context.WithCancel(requestContext)
	}
	bifrostContext := gateway.newBifrostContext(providerContext, prepared)
	bifrostRequest := wireRequest.ToBifrostResponsesRequest(bifrostContext)
	bifrostRequest.Provider = prepared.Provider
	bifrostRequest.Model = prepared.Model
	bifrostRequest.Fallbacks = prepared.Fallbacks
	if stream {
		gateway.handleAnthropicMessagesStream(ctx, bifrostContext, bifrostRequest, prepared, cancelProvider)
		return
	}
	response, bifrostErr := gateway.config.Client.ResponsesRequest(bifrostContext, bifrostRequest)
	if bifrostErr != nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if response == nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_response") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}
	if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeSucceeded, response.Usage.ToBifrostLLMUsage(), "") {
		return
	}
	writeJSON(ctx, fasthttp.StatusOK, anthropic.ToAnthropicResponsesResponse(bifrostContext, response))
}

func (gateway *Gateway) handleAnthropicCountTokens(ctx *fasthttp.RequestCtx) {
	requestContext, identity, ok := gateway.authenticate(ctx)
	if !ok {
		return
	}
	var wireRequest anthropic.AnthropicMessageRequest
	if err := json.Unmarshal(ctx.PostBody(), &wireRequest); err != nil || wireRequest.Model == "" {
		writeError(ctx, fasthttp.StatusBadRequest, "invalid_request", "request is invalid")
		return
	}
	prepared, ok := gateway.prepare(ctx, requestContext, identity, Request{
		Protocol: ProtocolAnthropic, Operation: OperationCountTokens, Alias: wireRequest.Model,
	})
	if !ok {
		return
	}
	client, ok := gateway.config.Client.(countTokensClient)
	if !ok {
		if !gateway.settleOrError(ctx, requestContext, prepared, OutcomeFailed, nil, "operation_unavailable") {
			return
		}
		writeError(ctx, fasthttp.StatusNotImplemented, "operation_unavailable", "token counting is unavailable")
		return
	}
	bifrostContext := gateway.newBifrostContext(requestContext, prepared)
	bifrostRequest := wireRequest.ToBifrostResponsesRequest(bifrostContext)
	bifrostRequest.Provider = prepared.Provider
	bifrostRequest.Model = prepared.Model
	bifrostRequest.Fallbacks = prepared.Fallbacks
	response, bifrostErr := client.CountTokensRequest(bifrostContext, bifrostRequest)
	if bifrostErr != nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if response == nil {
		if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_response") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}
	usage := &schemas.BifrostLLMUsage{PromptTokens: response.InputTokens, TotalTokens: response.InputTokens}
	if !gateway.settleOrError(ctx, requestContext, resolvedPrepared(bifrostContext, prepared), OutcomeSucceeded, usage, "") {
		return
	}
	writeJSON(ctx, fasthttp.StatusOK, anthropic.ToAnthropicCountTokensResponse(response))
}

func (gateway *Gateway) handleOpenAIChatStream(ctx *fasthttp.RequestCtx, bifrostContext *schemas.BifrostContext, request *schemas.BifrostChatRequest, prepared PreparedRequest, cancelProvider context.CancelFunc) {
	streamStartedAt := time.Now()
	stream, bifrostErr := gateway.config.Client.ChatCompletionStreamRequest(bifrostContext, request)
	if bifrostErr != nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if stream == nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_stream") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}

	ctx.Response.Header.SetContentType("text/event-stream")
	ctx.Response.Header.Set("Cache-Control", "no-cache")
	ctx.Response.Header.Set("X-Accel-Buffering", "no")
	ctx.SetBodyStreamWriter(func(writer *bufio.Writer) {
		defer cancelProvider()
		outcome := OutcomeSucceeded
		var usage *schemas.BifrostLLMUsage
		var timeToFirstToken time.Duration
		var errorCode string
		for chunk := range stream {
			if chunk == nil {
				continue
			}
			if timeToFirstToken == 0 {
				timeToFirstToken = time.Since(streamStartedAt)
			}
			if chunk.BifrostError != nil {
				outcome = OutcomeFailed
				errorCode = "provider_stream_failed"
				payload, _ := json.Marshal(map[string]any{"error": map[string]string{"code": "provider_stream_failed", "message": "model stream failed"}})
				_, _ = fmt.Fprintf(writer, "data: %s\n\n", payload)
				_ = writer.Flush()
				break
			}
			if chunk.BifrostChatResponse != nil && chunk.BifrostChatResponse.Usage != nil {
				usage = chunk.BifrostChatResponse.Usage
			}
			payload, err := json.Marshal(chunk)
			if err != nil {
				outcome = OutcomeFailed
				errorCode = "response_encoding_failed"
				break
			}
			_, _ = fmt.Fprintf(writer, "data: %s\n\n", payload)
			if err := writer.Flush(); err != nil {
				outcome = OutcomeCancelled
				errorCode = "client_disconnected"
				cancelProvider()
				break
			}
		}
		prepared = resolvedPrepared(bifrostContext, prepared)
		if err := gateway.observeTerminalStreamAttempt(bifrostContext, prepared, outcome, usage, time.Since(streamStartedAt), errorCode); err != nil {
			outcome, errorCode = OutcomeFailed, "usage_accounting_failed"
		}
		if err := gateway.settleWithTiming(bifrostContext, prepared, outcome, usage, timeToFirstToken, errorCode); err != nil {
			payload, _ := json.Marshal(map[string]any{"error": map[string]string{"code": "usage_settlement_failed", "message": "request accounting could not be confirmed"}})
			_, _ = fmt.Fprintf(writer, "data: %s\n\n", payload)
			_ = writer.Flush()
			return
		}
		if outcome == OutcomeSucceeded {
			_, _ = fmt.Fprint(writer, "data: [DONE]\n\n")
			_ = writer.Flush()
		}
	})
}

func (gateway *Gateway) handleOpenAIResponsesStream(ctx *fasthttp.RequestCtx, bifrostContext *schemas.BifrostContext, request *schemas.BifrostResponsesRequest, prepared PreparedRequest, cancelProvider context.CancelFunc) {
	streamStartedAt := time.Now()
	stream, bifrostErr := gateway.config.Client.ResponsesStreamRequest(bifrostContext, request)
	if bifrostErr != nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if stream == nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_stream") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}

	setStreamHeaders(ctx)
	ctx.SetBodyStreamWriter(func(writer *bufio.Writer) {
		defer cancelProvider()
		outcome := OutcomeSucceeded
		var usage *schemas.BifrostLLMUsage
		var timeToFirstToken time.Duration
		var errorCode string
		var terminalResponse *schemas.BifrostResponsesStreamResponse
		for chunk := range stream {
			if chunk == nil {
				continue
			}
			if timeToFirstToken == 0 {
				timeToFirstToken = time.Since(streamStartedAt)
			}
			if chunk.BifrostError != nil {
				outcome = OutcomeFailed
				errorCode = "provider_stream_failed"
				if !writeSSE(writer, string(schemas.ResponsesStreamResponseTypeError), map[string]any{"error": map[string]string{"code": errorCode, "message": "model stream failed"}}) {
					outcome = OutcomeCancelled
					errorCode = "client_disconnected"
				}
				break
			}
			response := chunk.BifrostResponsesStreamResponse
			if response == nil {
				continue
			}
			response = response.WithDefaults()
			if response == nil {
				continue
			}
			if response.Response != nil && response.Response.Usage != nil {
				usage = response.Response.Usage.ToBifrostLLMUsage()
			}
			if response.Type == schemas.ResponsesStreamResponseTypeCompleted || response.Type == schemas.ResponsesStreamResponseTypeIncomplete ||
				response.Type == schemas.ResponsesStreamResponseTypeFailed {
				terminalResponse = response
				if response.Type != schemas.ResponsesStreamResponseTypeCompleted {
					outcome = OutcomeFailed
					errorCode = "provider_stream_incomplete"
				}
				continue
			}
			if !writeSSE(writer, string(response.Type), response) {
				outcome = OutcomeCancelled
				errorCode = "client_disconnected"
				cancelProvider()
				break
			}
		}
		prepared = resolvedPrepared(bifrostContext, prepared)
		if err := gateway.observeTerminalStreamAttempt(bifrostContext, prepared, outcome, usage, time.Since(streamStartedAt), errorCode); err != nil {
			outcome, errorCode = OutcomeFailed, "usage_accounting_failed"
		}
		if err := gateway.settleWithTiming(bifrostContext, prepared, outcome, usage, timeToFirstToken, errorCode); err != nil {
			_ = writeSSE(writer, string(schemas.ResponsesStreamResponseTypeError), map[string]any{"error": map[string]string{
				"code": "usage_settlement_failed", "message": "request accounting could not be confirmed",
			}})
			return
		}
		if outcome != OutcomeCancelled && terminalResponse != nil {
			_ = writeSSE(writer, string(terminalResponse.Type), terminalResponse)
		}
	})
}

func (gateway *Gateway) handleAnthropicMessagesStream(ctx *fasthttp.RequestCtx, bifrostContext *schemas.BifrostContext, request *schemas.BifrostResponsesRequest, prepared PreparedRequest, cancelProvider context.CancelFunc) {
	streamStartedAt := time.Now()
	stream, bifrostErr := gateway.config.Client.ResponsesStreamRequest(bifrostContext, request)
	if bifrostErr != nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "provider_request_failed") {
			return
		}
		writeError(ctx, providerStatusCode(bifrostErr), "provider_request_failed", "model request failed")
		return
	}
	if stream == nil {
		cancelProvider()
		if !gateway.settleOrError(ctx, ctx, resolvedPrepared(bifrostContext, prepared), OutcomeFailed, nil, "empty_provider_stream") {
			return
		}
		writeError(ctx, fasthttp.StatusBadGateway, "provider_request_failed", "model request failed")
		return
	}

	setStreamHeaders(ctx)
	ctx.SetBodyStreamWriter(func(writer *bufio.Writer) {
		defer cancelProvider()
		outcome := OutcomeSucceeded
		var usage *schemas.BifrostLLMUsage
		var timeToFirstToken time.Duration
		var errorCode string
		var terminalEvents []*anthropic.AnthropicStreamEvent
		for chunk := range stream {
			if chunk == nil {
				continue
			}
			if timeToFirstToken == 0 {
				timeToFirstToken = time.Since(streamStartedAt)
			}
			if chunk.BifrostError != nil {
				outcome = OutcomeFailed
				errorCode = "provider_stream_failed"
				if !writeSSE(writer, "error", map[string]any{"type": "error", "error": map[string]string{"type": errorCode, "message": "model stream failed"}}) {
					outcome = OutcomeCancelled
					errorCode = "client_disconnected"
				}
				break
			}
			response := chunk.BifrostResponsesStreamResponse
			if response == nil {
				continue
			}
			if response.Response != nil && response.Response.Usage != nil {
				usage = response.Response.Usage.ToBifrostLLMUsage()
			}
			for _, event := range anthropic.ToAnthropicResponsesStreamResponse(bifrostContext, response) {
				if event == nil {
					continue
				}
				if event.Type == anthropic.AnthropicStreamEventTypeMessageStop {
					terminalEvents = append(terminalEvents, event)
					continue
				}
				if !writeSSE(writer, string(event.Type), event) {
					outcome = OutcomeCancelled
					errorCode = "client_disconnected"
					cancelProvider()
					break
				}
			}
			if outcome == OutcomeCancelled {
				break
			}
		}
		prepared = resolvedPrepared(bifrostContext, prepared)
		if err := gateway.observeTerminalStreamAttempt(bifrostContext, prepared, outcome, usage, time.Since(streamStartedAt), errorCode); err != nil {
			outcome, errorCode = OutcomeFailed, "usage_accounting_failed"
		}
		if err := gateway.settleWithTiming(bifrostContext, prepared, outcome, usage, timeToFirstToken, errorCode); err != nil {
			_ = writeSSE(writer, "error", map[string]any{"type": "error", "error": map[string]string{
				"type": "usage_settlement_failed", "message": "request accounting could not be confirmed",
			}})
			return
		}
		if outcome == OutcomeSucceeded {
			for _, event := range terminalEvents {
				if !writeSSE(writer, string(event.Type), event) {
					break
				}
			}
		}
	})
}

func resolvedPrepared(ctx *schemas.BifrostContext, prepared PreparedRequest) PreparedRequest {
	runtimeProvider := prepared.Provider
	providerID := ""
	if ctx == nil {
		prepared.Provider, prepared.providerID = prepared.resolveProvider(runtimeProvider, providerID)
		return prepared
	}
	if route, ok := ctx.Value(schemas.BifrostContextKeyRoutingInfo).(schemas.RoutingInfo); ok {
		if route.Provider != "" {
			runtimeProvider = route.Provider
		}
		providerID = route.Key
		if route.Model != "" {
			prepared.Model = route.Model
		}
	}
	prepared.Provider, prepared.providerID = prepared.resolveProvider(runtimeProvider, providerID)
	prepared.attemptIndex, _ = ctx.Value(schemas.BifrostContextKeyFallbackIndex).(int)
	return prepared
}

func (prepared PreparedRequest) resolveProvider(runtime schemas.ModelProvider, keyID string) (schemas.ModelProvider, string) {
	provider := runtime
	if logical, ok := prepared.ProviderKinds[runtime]; ok && logical != "" {
		provider = logical
	}
	providerID := keyID
	if providerID == "" {
		providerID = prepared.ProviderIDs[runtime]
	}
	return provider, providerID
}

func (gateway *Gateway) observeTerminalStreamAttempt(ctx *schemas.BifrostContext, prepared PreparedRequest, outcome Outcome, usage *schemas.BifrostLLMUsage, latency time.Duration, errorCode string) error {
	if gateway.config.ObserveAttempt == nil {
		return nil
	}
	index, _ := ctx.Value(schemas.BifrostContextKeyFallbackIndex).(int)
	providerID := ""
	if route, ok := ctx.Value(schemas.BifrostContextKeyRoutingInfo).(schemas.RoutingInfo); ok {
		providerID = route.Key
	}
	observeContext, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	return gateway.config.ObserveAttempt(observeContext, Attempt{
		ReservationID: prepared.ReservationID,
		AttemptIndex:  index,
		Provider:      prepared.Provider,
		ProviderID:    providerID,
		Model:         prepared.Model,
		Outcome:       outcome,
		Usage:         usage,
		Latency:       latency,
		ErrorCode:     errorCode,
		RequestID:     prepared.requestID,
		TraceID:       prepared.traceID,
		Protocol:      prepared.protocol,
		Operation:     prepared.operation,
		Alias:         prepared.alias,
	})
}

func setStreamHeaders(ctx *fasthttp.RequestCtx) {
	ctx.Response.Header.SetContentType("text/event-stream")
	ctx.Response.Header.Set("Cache-Control", "no-cache")
	ctx.Response.Header.Set("X-Accel-Buffering", "no")
}

func writeSSE(writer *bufio.Writer, event string, value any) bool {
	payload, err := json.Marshal(value)
	if err != nil {
		return false
	}
	if event != "" {
		if _, err := fmt.Fprintf(writer, "event: %s\n", event); err != nil {
			return false
		}
	}
	if _, err := fmt.Fprintf(writer, "data: %s\n\n", payload); err != nil {
		return false
	}
	return writer.Flush() == nil
}

func (gateway *Gateway) settle(ctx context.Context, prepared PreparedRequest, outcome Outcome, usage *schemas.BifrostLLMUsage, errorCode string) error {
	return gateway.settleWithTiming(ctx, prepared, outcome, usage, 0, errorCode)
}

func (gateway *Gateway) settleWithTiming(ctx context.Context, prepared PreparedRequest, outcome Outcome, usage *schemas.BifrostLLMUsage, timeToFirstToken time.Duration, errorCode string) error {
	settle := func() error {
		if prepared.terminal != nil && prepared.terminal.release != nil {
			defer prepared.terminal.release()
		}
		if gateway.config.Settle == nil {
			return nil
		}
		settleContext, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		return gateway.config.Settle(settleContext, Settlement{
			ReservationID:    prepared.ReservationID,
			AttemptIndex:     prepared.attemptIndex,
			Provider:         prepared.Provider,
			ProviderID:       prepared.providerID,
			Model:            prepared.Model,
			Outcome:          outcome,
			Usage:            usage,
			TimeToFirstToken: timeToFirstToken,
			ErrorCode:        errorCode,
			RequestID:        prepared.requestID,
			TraceID:          prepared.traceID,
			Protocol:         prepared.protocol,
			Operation:        prepared.operation,
			Alias:            prepared.alias,
		})
	}
	if prepared.terminal == nil {
		return settle()
	}
	prepared.terminal.once.Do(func() { prepared.terminal.err = settle() })
	return prepared.terminal.err
}

func (gateway *Gateway) settleOrError(responseContext *fasthttp.RequestCtx, settleContext context.Context, prepared PreparedRequest, outcome Outcome, usage *schemas.BifrostLLMUsage, errorCode string) bool {
	if err := gateway.settle(settleContext, prepared, outcome, usage, errorCode); err != nil {
		writeError(responseContext, fasthttp.StatusServiceUnavailable, "usage_settlement_failed", "request accounting could not be confirmed")
		return false
	}
	return true
}

func providerStatusCode(err *schemas.BifrostError) int {
	if err == nil || err.StatusCode == nil || *err.StatusCode < 400 || *err.StatusCode > 599 {
		return fasthttp.StatusBadGateway
	}
	return *err.StatusCode
}

func writeJSON(ctx *fasthttp.RequestCtx, statusCode int, value any) {
	payload, err := json.Marshal(value)
	if err != nil {
		writeError(ctx, fasthttp.StatusInternalServerError, "response_encoding_failed", "response could not be encoded")
		return
	}
	ctx.SetContentType("application/json; charset=utf-8")
	ctx.SetStatusCode(statusCode)
	ctx.SetBody(payload)
}

func writeError(ctx *fasthttp.RequestCtx, statusCode int, code, message string) {
	writeJSON(ctx, statusCode, map[string]any{
		"error": map[string]string{
			"code":    code,
			"message": message,
		},
	})
}

func int64Value(value *int) int64 {
	if value == nil || *value < 0 {
		return 0
	}
	return int64(*value)
}

func correlatedContext(ctx *fasthttp.RequestCtx) (context.Context, correlation) {
	requestID := strings.TrimSpace(string(ctx.Request.Header.Peek("X-Request-ID")))
	if !validRequestID(requestID) {
		requestID = uuid.NewString()
	}
	carrier := propagation.MapCarrier{
		"traceparent": strings.TrimSpace(string(ctx.Request.Header.Peek("traceparent"))),
		"tracestate":  strings.TrimSpace(string(ctx.Request.Header.Peek("tracestate"))),
	}
	requestContext := propagation.TraceContext{}.Extract(context.Context(ctx), carrier)
	spanContext := trace.SpanContextFromContext(requestContext)
	if !spanContext.IsValid() {
		spanContext = newSpanContext()
		requestContext = trace.ContextWithRemoteSpanContext(requestContext, spanContext)
	}
	value := correlation{requestID: requestID, traceID: spanContext.TraceID().String(), parentSpanID: spanContext.SpanID().String()}
	return context.WithValue(requestContext, correlationContextKey{}, value), value
}

func newSpanContext() trace.SpanContext {
	var traceID trace.TraceID
	var spanID trace.SpanID
	if _, err := rand.Read(traceID[:]); err != nil {
		return trace.SpanContext{}
	}
	if _, err := rand.Read(spanID[:]); err != nil {
		return trace.SpanContext{}
	}
	return trace.NewSpanContext(trace.SpanContextConfig{TraceID: traceID, SpanID: spanID, TraceFlags: trace.FlagsSampled, Remote: true})
}

func validRequestID(value string) bool {
	if len(value) < 8 || len(value) > 128 {
		return false
	}
	for _, character := range value {
		if character != '-' && character != '_' && character != '.' &&
			(character < 'a' || character > 'z') && (character < 'A' || character > 'Z') &&
			(character < '0' || character > '9') {
			return false
		}
	}
	return true
}
