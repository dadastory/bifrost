package embeddedhttp

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/providers/openai"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
	"github.com/valyala/fasthttp"
)

type fakeClient struct {
	chatRequest      *schemas.BifrostChatRequest
	responsesRequest *schemas.BifrostResponsesRequest
	chatStream       chan *schemas.BifrostStreamChunk
	responsesStream  chan *schemas.BifrostStreamChunk
	onChat           func(*schemas.BifrostContext, *schemas.BifrostChatRequest)
	onChatStream     func(*schemas.BifrostContext)
	countRequest     *schemas.BifrostResponsesRequest
}

func (client *fakeClient) CountTokensRequest(_ *schemas.BifrostContext, request *schemas.BifrostResponsesRequest) (*schemas.BifrostCountTokensResponse, *schemas.BifrostError) {
	client.countRequest = request
	total := 7
	return &schemas.BifrostCountTokensResponse{Model: request.Model, InputTokens: total, TotalTokens: &total}, nil
}

func (client *fakeClient) ChatCompletionRequest(ctx *schemas.BifrostContext, request *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError) {
	client.chatRequest = request
	if client.onChat != nil {
		client.onChat(ctx, request)
	}
	content := "ready"
	return &schemas.BifrostChatResponse{
		ID:      "response-1",
		Model:   request.Model,
		Object:  "chat.completion",
		Choices: []schemas.BifrostResponseChoice{{ChatNonStreamResponseChoice: &schemas.ChatNonStreamResponseChoice{Message: &schemas.ChatMessage{Content: &schemas.ChatMessageContent{ContentStr: &content}}}}},
	}, nil
}

func (client *fakeClient) ChatCompletionStreamRequest(ctx *schemas.BifrostContext, _ *schemas.BifrostChatRequest) (chan *schemas.BifrostStreamChunk, *schemas.BifrostError) {
	if client.onChatStream != nil {
		client.onChatStream(ctx)
	}
	if client.chatStream != nil {
		return client.chatStream, nil
	}
	stream := make(chan *schemas.BifrostStreamChunk)
	close(stream)
	return stream, nil
}

func (client *fakeClient) ResponsesRequest(_ *schemas.BifrostContext, request *schemas.BifrostResponsesRequest) (*schemas.BifrostResponsesResponse, *schemas.BifrostError) {
	client.responsesRequest = request
	id := "response-1"
	status := "completed"
	return &schemas.BifrostResponsesResponse{ID: &id, Object: "response", Model: request.Model, Status: &status,
		Output: []schemas.ResponsesMessage{}, Usage: &schemas.ResponsesResponseUsage{}}, nil
}

func (client *fakeClient) ResponsesStreamRequest(_ *schemas.BifrostContext, _ *schemas.BifrostResponsesRequest) (chan *schemas.BifrostStreamChunk, *schemas.BifrostError) {
	if client.responsesStream != nil {
		return client.responsesStream, nil
	}
	stream := make(chan *schemas.BifrostStreamChunk)
	close(stream)
	return stream, nil
}

func (*fakeClient) EmbeddingRequest(_ *schemas.BifrostContext, _ *schemas.BifrostEmbeddingRequest) (*schemas.BifrostEmbeddingResponse, *schemas.BifrostError) {
	return nil, nil
}

func perform(handler fasthttp.RequestHandler, method, path, body, authorization string) *fasthttp.Response {
	return performWithHeaders(handler, method, path, body, authorization, nil)
}

func performWithHeaders(handler fasthttp.RequestHandler, method, path, body, authorization string, headers map[string]string) *fasthttp.Response {
	request := fasthttp.AcquireRequest()
	response := fasthttp.AcquireResponse()
	request.Header.SetMethod(method)
	request.SetRequestURI(path)
	request.Header.SetContentType("application/json")
	if authorization != "" {
		request.Header.Set("Authorization", authorization)
	}
	for name, value := range headers {
		request.Header.Set(name, value)
	}
	request.SetBodyString(body)
	ctx := &fasthttp.RequestCtx{}
	ctx.Init(request, nil, nil)
	handler(ctx)
	// Materialize a streaming writer the same way the FastHTTP server does
	// before copying the response into this test-owned value.
	_ = ctx.Response.Body()
	ctx.Response.CopyTo(response)
	fasthttp.ReleaseRequest(request)
	return response
}

func TestGatewayPropagatesBoundedRequestAndW3CTraceCorrelation(t *testing.T) {
	t.Parallel()

	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: &fakeClient{},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "provider-model"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	const requestID = "request-safe-123"
	const traceID = "0af7651916cd43dd8448eb211c80319c"
	response := performWithHeaders(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key", map[string]string{
			"X-Request-ID": requestID,
			"traceparent":  "00-" + traceID + "-b7ad6b7169203331-01",
		})
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.Equal(t, requestID, string(response.Header.Peek("X-Request-ID")))
	fasthttp.ReleaseResponse(response)

	terminal := <-settled
	require.Equal(t, requestID, terminal.RequestID)
	require.Equal(t, traceID, terminal.TraceID)
	require.Equal(t, ProtocolOpenAI, terminal.Protocol)
	require.Equal(t, OperationChatCompletions, terminal.Operation)
	require.Equal(t, "assistant", terminal.Alias)
}

func TestGatewayReplacesUnsafeRequestIdentity(t *testing.T) {
	t.Parallel()

	gateway, err := New(Config{
		Authenticate: func(context.Context, Credential) (Identity, error) { return Identity{}, nil },
		ListModels:   func(context.Context, Identity) ([]Model, error) { return nil, nil },
	})
	require.NoError(t, err)
	response := performWithHeaders(gateway.Handler(), fasthttp.MethodGet, "/openai/v1/models", "", "Bearer scoped-key",
		map[string]string{"X-Request-ID": "Bearer secret value"})
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.NotEqual(t, "Bearer secret value", string(response.Header.Peek("X-Request-ID")))
	require.True(t, validRequestID(string(response.Header.Peek("X-Request-ID"))))
	fasthttp.ReleaseResponse(response)
}

func TestGatewayPassesThePrivateAssistantRoutingContextToTheHost(t *testing.T) {
	t.Parallel()

	var received Credential
	gateway, err := New(Config{
		Authenticate: func(_ context.Context, credential Credential) (Identity, error) {
			received = credential
			return Identity{ScopeKind: "user", ScopeID: "user-1"}, nil
		},
		ListModels: func(context.Context, Identity) ([]Model, error) { return nil, nil },
	})
	require.NoError(t, err)
	response := performWithHeaders(gateway.Handler(), fasthttp.MethodGet, "/anthropic/v1/models", "", "Bearer internal-placeholder",
		map[string]string{"X-FlashYun-Assistant-Context": "signed-routing-context"})
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.Equal(t, "Bearer internal-placeholder", received.Authorization)
	require.Equal(t, "signed-routing-context", received.AssistantContext)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayDoesNotExposeBifrostControlSubsystems(t *testing.T) {
	t.Parallel()

	gateway, err := New(Config{Ready: func(context.Context) error { return nil }})
	require.NoError(t, err)
	for _, path := range []string{"/", "/ui", "/api/config", "/mcp", "/sidekiq", "/metrics"} {
		response := perform(gateway.Handler(), fasthttp.MethodGet, path, "", "")
		require.Equal(t, fasthttp.StatusNotFound, response.StatusCode(), path)
		fasthttp.ReleaseResponse(response)
	}

	response := perform(gateway.Handler(), fasthttp.MethodGet, "/health", "", "")
	require.Equal(t, fasthttp.StatusNoContent, response.StatusCode())
	fasthttp.ReleaseResponse(response)
}

func TestGatewayAdaptsAnthropicCountTokensThroughTheScopedBifrostClient(t *testing.T) {
	t.Parallel()

	client := &fakeClient{}
	var preparedRequest Request
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(_ context.Context, credential Credential) (Identity, error) {
			require.Equal(t, "Bearer agent-run-capability", credential.Authorization)
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(_ context.Context, _ Identity, request Request) (PreparedRequest, error) {
			preparedRequest = request
			return PreparedRequest{ReservationID: "reservation-count", Provider: schemas.OpenAI, Model: "provider-model"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := performWithHeaders(gateway.Handler(), fasthttp.MethodPost, "/anthropic/v1/messages/count_tokens",
		`{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`,
		"", map[string]string{"x-api-key": "agent-run-capability", "anthropic-version": "2023-06-01"})
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.JSONEq(t, `{"input_tokens":7}`, string(response.Body()))
	fasthttp.ReleaseResponse(response)

	require.Equal(t, ProtocolAnthropic, preparedRequest.Protocol)
	require.Equal(t, OperationCountTokens, preparedRequest.Operation)
	require.Equal(t, "assistant", preparedRequest.Alias)
	require.NotNil(t, client.countRequest)
	require.Equal(t, schemas.OpenAI, client.countRequest.Provider)
	require.Equal(t, "provider-model", client.countRequest.Model)
	result := <-settled
	require.Equal(t, OutcomeSucceeded, result.Outcome)
	require.Equal(t, OperationCountTokens, result.Operation)
	require.Equal(t, 7, result.Usage.PromptTokens)
}

func TestGatewayHealthFailsClosedWhenTheHostAuthorityIsUnavailable(t *testing.T) {
	t.Parallel()

	for name, ready := range map[string]func(context.Context) error{
		"missing": nil,
		"failed":  func(context.Context) error { return errors.New("database unavailable") },
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			gateway, err := New(Config{Ready: ready})
			require.NoError(t, err)
			response := perform(gateway.Handler(), fasthttp.MethodGet, "/health", "", "")
			require.Equal(t, fasthttp.StatusServiceUnavailable, response.StatusCode())
			require.NotContains(t, string(response.Body()), "database unavailable")
			fasthttp.ReleaseResponse(response)
		})
	}
}

func TestGatewayAuthenticatesAndUsesCoreOpenAIConversion(t *testing.T) {
	t.Parallel()

	client := &fakeClient{}
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(_ context.Context, credential Credential) (Identity, error) {
			if credential.Authorization != "Bearer scoped-key" {
				return Identity{}, errors.New("invalid credential")
			}
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(_ context.Context, _ Identity, request Request) (PreparedRequest, error) {
			require.Equal(t, ProtocolOpenAI, request.Protocol)
			require.Equal(t, OperationChatCompletions, request.Operation)
			require.Equal(t, "assistant", request.Alias)
			return PreparedRequest{
				ReservationID: "reservation-1",
				Provider:      schemas.OpenAI,
				Model:         "gpt-4o-mini",
			}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	body := `{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`
	unauthorized := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions", body, "")
	require.Equal(t, fasthttp.StatusUnauthorized, unauthorized.StatusCode())
	fasthttp.ReleaseResponse(unauthorized)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions", body, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.Contains(t, string(response.Body()), `"id":"response-1"`)
	require.NotNil(t, client.chatRequest)
	require.Equal(t, schemas.OpenAI, client.chatRequest.Provider)
	require.Equal(t, "gpt-4o-mini", client.chatRequest.Model)
	fasthttp.ReleaseResponse(response)

	result := <-settled
	require.Equal(t, "reservation-1", result.ReservationID)
	require.Equal(t, OutcomeSucceeded, result.Outcome)
	require.Equal(t, schemas.OpenAI, result.Provider)
	require.Equal(t, "gpt-4o-mini", result.Model)

	var _ = openai.OpenAIChatRequest{}
}

func TestGatewayUsesCanonicalAnthropicToolConversion(t *testing.T) {
	t.Parallel()

	client := &fakeClient{}
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "team", ScopeID: "team-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(_ context.Context, _ Identity, request Request) (PreparedRequest, error) {
			require.Equal(t, ProtocolAnthropic, request.Protocol)
			require.Equal(t, OperationMessages, request.Operation)
			require.Equal(t, "assistant", request.Alias)
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.Anthropic, Model: "claude-sonnet"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/anthropic/v1/messages", `{
		"model":"assistant","max_tokens":64,
		"messages":[{"role":"user","content":"What is the weather?"}],
		"tools":[{"name":"get_weather","description":"Get current weather","input_schema":{
			"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]
	}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.NotNil(t, client.responsesRequest)
	require.Equal(t, schemas.Anthropic, client.responsesRequest.Provider)
	require.Equal(t, "claude-sonnet", client.responsesRequest.Model)
	require.NotNil(t, client.responsesRequest.Params)
	require.Len(t, client.responsesRequest.Params.Tools, 1)
	require.NotNil(t, client.responsesRequest.Params.Tools[0].Name)
	require.Equal(t, "get_weather", *client.responsesRequest.Params.Tools[0].Name)
	terminal := <-settled
	require.Equal(t, OutcomeSucceeded, terminal.Outcome)
	require.Equal(t, ProtocolAnthropic, terminal.Protocol)
	require.Equal(t, OperationMessages, terminal.Operation)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayPreservesNativeAnthropicWebSearchForProviderTranslation(t *testing.T) {
	t.Parallel()

	client := &fakeClient{}
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(_ context.Context, _ Identity, request Request) (PreparedRequest, error) {
			require.Equal(t, ProtocolAnthropic, request.Protocol)
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-search"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/anthropic/v1/messages", `{
		"model":"assistant","max_tokens":64,
		"messages":[{"role":"user","content":"Search the current release."}],
		"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":3,
			"allowed_domains":["example.com"]}]
	}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.NotNil(t, client.responsesRequest)
	require.Equal(t, schemas.OpenAI, client.responsesRequest.Provider)
	require.Equal(t, "gpt-search", client.responsesRequest.Model)
	require.NotNil(t, client.responsesRequest.Params)
	require.Len(t, client.responsesRequest.Params.Tools, 1)
	tool := client.responsesRequest.Params.Tools[0]
	require.Equal(t, schemas.ResponsesToolTypeWebSearch, tool.Type)
	require.NotNil(t, tool.ResponsesToolWebSearch)
	require.Equal(t, 3, *tool.ResponsesToolWebSearch.MaxUses)
	require.Equal(t, []string{"example.com"}, tool.ResponsesToolWebSearch.Filters.AllowedDomains)
	require.Equal(t, OutcomeSucceeded, (<-settled).Outcome)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayAcceptsNativeAnthropicKeyAndRejectsAmbiguousCredentials(t *testing.T) {
	t.Parallel()

	gateway, err := New(Config{
		Authenticate: func(_ context.Context, credential Credential) (Identity, error) {
			if credential.Authorization != "Bearer scoped-key" {
				return Identity{}, errors.New("invalid credential")
			}
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		ListModels: func(context.Context, Identity) ([]Model, error) { return nil, nil },
	})
	require.NoError(t, err)

	native := performWithHeaders(gateway.Handler(), fasthttp.MethodGet, "/anthropic/v1/models", "", "",
		map[string]string{"x-api-key": "scoped-key"})
	require.Equal(t, fasthttp.StatusOK, native.StatusCode())
	fasthttp.ReleaseResponse(native)

	ambiguous := performWithHeaders(gateway.Handler(), fasthttp.MethodGet, "/anthropic/v1/models", "", "Bearer scoped-key",
		map[string]string{"x-api-key": "scoped-key"})
	require.Equal(t, fasthttp.StatusUnauthorized, ambiguous.StatusCode())
	fasthttp.ReleaseResponse(ambiguous)

	wrongProtocol := performWithHeaders(gateway.Handler(), fasthttp.MethodGet, "/openai/v1/models", "", "",
		map[string]string{"x-api-key": "scoped-key"})
	require.Equal(t, fasthttp.StatusUnauthorized, wrongProtocol.StatusCode())
	fasthttp.ReleaseResponse(wrongProtocol)
}

func TestGatewayRejectsUnauthenticatedBodyBeforeProtocolParsing(t *testing.T) {
	t.Parallel()

	authenticated := 0
	prepared := 0
	gateway, err := New(Config{
		Client: &fakeClient{},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			authenticated++
			return Identity{}, errors.New("invalid credential")
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			prepared++
			return PreparedRequest{}, nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions", "{not-json", "")
	require.Equal(t, fasthttp.StatusUnauthorized, response.StatusCode())
	require.Equal(t, 1, authenticated)
	require.Zero(t, prepared)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayListsOnlyHostProjectedLogicalModels(t *testing.T) {
	t.Parallel()

	gateway, err := New(Config{
		Authenticate: func(_ context.Context, credential Credential) (Identity, error) {
			require.Equal(t, "Bearer scoped-key", credential.Authorization)
			return Identity{ScopeKind: "team", ScopeID: "team-1", CredentialID: "credential-1"}, nil
		},
		ListModels: func(_ context.Context, identity Identity) ([]Model, error) {
			require.Equal(t, "team-1", identity.ScopeID)
			return []Model{{ID: "assistant", DisplayName: "Team assistant", CreatedAt: time.Unix(100, 0)}}, nil
		},
	})
	require.NoError(t, err)

	openAI := perform(gateway.Handler(), fasthttp.MethodGet, "/openai/v1/models", "", "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, openAI.StatusCode())
	require.JSONEq(t, `{"object":"list","data":[{"id":"assistant","object":"model","created":100,"owned_by":"flashyun"}]}`, string(openAI.Body()))
	fasthttp.ReleaseResponse(openAI)

	anthropic := perform(gateway.Handler(), fasthttp.MethodGet, "/anthropic/v1/models", "", "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, anthropic.StatusCode())
	require.Contains(t, string(anthropic.Body()), `"display_name":"Team assistant"`)
	require.NotContains(t, string(anthropic.Body()), "provider")
	fasthttp.ReleaseResponse(anthropic)
}

func TestGatewaySettlesOneLogicalRequestExactlyOnceAcrossCallbackRace(t *testing.T) {
	t.Parallel()

	var callbacks atomic.Int64
	var releases atomic.Int64
	gateway, err := New(Config{
		Settle: func(context.Context, Settlement) error {
			callbacks.Add(1)
			return nil
		},
	})
	require.NoError(t, err)
	prepared := PreparedRequest{
		ReservationID: "reservation-1",
		Provider:      schemas.OpenAI,
		Model:         "gpt-4o-mini",
		terminal:      &terminalState{release: func() { releases.Add(1) }},
	}

	var wait sync.WaitGroup
	errorsSeen := make(chan error, 32)
	for range 32 {
		wait.Add(1)
		go func() {
			defer wait.Done()
			errorsSeen <- gateway.settle(context.Background(), prepared, OutcomeCancelled, nil, "client_disconnected")
		}()
	}
	wait.Wait()
	close(errorsSeen)
	for settleErr := range errorsSeen {
		require.NoError(t, settleErr)
	}
	require.Equal(t, int64(1), callbacks.Load())
	require.Equal(t, int64(1), releases.Load())
}

func TestGatewayStreamingRecordsFirstTokenAndSettlesOnce(t *testing.T) {
	t.Parallel()

	stream := make(chan *schemas.BifrostStreamChunk, 1)
	stream <- &schemas.BifrostStreamChunk{BifrostChatResponse: &schemas.BifrostChatResponse{
		ID: "stream-1", Model: "gpt-4o-mini", Object: "chat.completion.chunk",
		Usage: &schemas.BifrostLLMUsage{PromptTokens: 2, CompletionTokens: 3, TotalTokens: 5},
	}}
	close(stream)
	settled := make(chan Settlement, 1)
	providerCancelled := make(chan struct{})
	gateway, err := New(Config{
		Client: &fakeClient{chatStream: stream, onChatStream: func(ctx *schemas.BifrostContext) {
			go func() {
				<-ctx.Done()
				close(providerCancelled)
			}()
		}},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-4o-mini"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","stream":true,"messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	require.Contains(t, string(response.Body()), "[DONE]")
	result := <-settled
	require.Equal(t, OutcomeSucceeded, result.Outcome)
	require.Positive(t, result.TimeToFirstToken)
	require.Equal(t, 5, result.Usage.TotalTokens)
	select {
	case <-providerCancelled:
	case <-time.After(time.Second):
		t.Fatal("provider context was not cancelled after stream completion")
	}
	select {
	case duplicate := <-settled:
		t.Fatalf("unexpected duplicate settlement: %#v", duplicate)
	default:
	}
	fasthttp.ReleaseResponse(response)
}

func TestGatewayStreamingDoesNotSignalDoneWhenSettlementFails(t *testing.T) {
	t.Parallel()

	stream := make(chan *schemas.BifrostStreamChunk, 1)
	stream <- &schemas.BifrostStreamChunk{BifrostChatResponse: &schemas.BifrostChatResponse{ID: "stream-1"}}
	close(stream)
	gateway, err := New(Config{
		Client: &fakeClient{chatStream: stream},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-4o-mini"}, nil
		},
		Settle: func(context.Context, Settlement) error { return errors.New("database unavailable") },
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","stream":true,"messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key")
	body := string(response.Body())
	require.NotContains(t, body, "[DONE]")
	require.Contains(t, body, `"code":"usage_settlement_failed"`)
	require.NotContains(t, body, "database unavailable")
	fasthttp.ReleaseResponse(response)
}

func TestGatewayResponsesStreamWithholdsTerminalSuccessUntilSettlement(t *testing.T) {
	t.Parallel()

	stream := make(chan *schemas.BifrostStreamChunk, 2)
	stream <- &schemas.BifrostStreamChunk{BifrostResponsesStreamResponse: &schemas.BifrostResponsesStreamResponse{
		Type: schemas.ResponsesStreamResponseTypeInProgress,
	}}
	stream <- &schemas.BifrostStreamChunk{BifrostResponsesStreamResponse: &schemas.BifrostResponsesStreamResponse{
		Type: schemas.ResponsesStreamResponseTypeCompleted,
	}}
	close(stream)
	gateway, err := New(Config{
		Client: &fakeClient{responsesStream: stream},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-4o-mini"}, nil
		},
		Settle: func(context.Context, Settlement) error { return errors.New("database unavailable") },
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/responses",
		`{"model":"assistant","stream":true,"input":"hello"}`, "Bearer scoped-key")
	body := string(response.Body())
	require.Contains(t, body, "response.in_progress")
	require.NotContains(t, body, "response.completed")
	require.Contains(t, body, `"code":"usage_settlement_failed"`)
	require.NotContains(t, body, "database unavailable")
	fasthttp.ReleaseResponse(response)
}

func TestGatewaySettlementUsesTheResolvedFallbackRoute(t *testing.T) {
	t.Parallel()

	client := &fakeClient{onChat: func(ctx *schemas.BifrostContext, _ *schemas.BifrostChatRequest) {
		ctx.SetValue(schemas.BifrostContextKeyFallbackIndex, 1)
		ctx.SetValue(schemas.BifrostContextKeyRoutingInfo, schemas.RoutingInfo{Provider: schemas.Anthropic, Model: "claude-sonnet"})
	}}
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-4o-mini"}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	result := <-settled
	require.Equal(t, 1, result.AttemptIndex)
	require.Equal(t, schemas.Anthropic, result.Provider)
	require.Equal(t, "claude-sonnet", result.Model)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayPreservesPhysicalIdentityForSameKindFallbacks(t *testing.T) {
	t.Parallel()
	primary := RuntimeProvider("56f49d63-f49a-4cb6-bb93-229f3dbeb66f")
	backup := RuntimeProvider("59403b18-50ab-43fb-bc64-b875211874e5")
	client := &fakeClient{onChat: func(ctx *schemas.BifrostContext, _ *schemas.BifrostChatRequest) {
		ctx.SetValue(schemas.BifrostContextKeyFallbackIndex, 1)
		ctx.SetValue(schemas.BifrostContextKeyRoutingInfo, schemas.RoutingInfo{
			Provider: backup, Model: "backup-model", Key: "59403b18-50ab-43fb-bc64-b875211874e5",
		})
	}}
	settled := make(chan Settlement, 1)
	gateway, err := New(Config{
		Client: client,
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{
				ReservationID: "reservation-1", Provider: primary, Model: "primary-model",
				ProviderKinds: map[schemas.ModelProvider]schemas.ModelProvider{primary: schemas.OpenAI, backup: schemas.OpenAI},
				ProviderIDs: map[schemas.ModelProvider]string{
					primary: "56f49d63-f49a-4cb6-bb93-229f3dbeb66f", backup: "59403b18-50ab-43fb-bc64-b875211874e5",
				},
			}, nil
		},
		Settle: func(_ context.Context, settlement Settlement) error {
			settled <- settlement
			return nil
		},
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusOK, response.StatusCode())
	result := <-settled
	require.Equal(t, 1, result.AttemptIndex)
	require.Equal(t, schemas.OpenAI, result.Provider)
	require.Equal(t, "59403b18-50ab-43fb-bc64-b875211874e5", result.ProviderID)
	require.Equal(t, "backup-model", result.Model)
	fasthttp.ReleaseResponse(response)
}

func TestGatewayFailsClosedWhenTerminalSettlementCannotBeConfirmed(t *testing.T) {
	t.Parallel()

	gateway, err := New(Config{
		Client: &fakeClient{},
		Authenticate: func(context.Context, Credential) (Identity, error) {
			return Identity{ScopeKind: "user", ScopeID: "user-1", CredentialID: "credential-1"}, nil
		},
		Prepare: func(context.Context, Identity, Request) (PreparedRequest, error) {
			return PreparedRequest{ReservationID: "reservation-1", Provider: schemas.OpenAI, Model: "gpt-4o-mini"}, nil
		},
		Settle: func(context.Context, Settlement) error { return errors.New("database unavailable") },
	})
	require.NoError(t, err)

	response := perform(gateway.Handler(), fasthttp.MethodPost, "/openai/v1/chat/completions",
		`{"model":"assistant","messages":[{"role":"user","content":"hello"}]}`, "Bearer scoped-key")
	require.Equal(t, fasthttp.StatusServiceUnavailable, response.StatusCode())
	require.Contains(t, string(response.Body()), `"code":"usage_settlement_failed"`)
	require.NotContains(t, string(response.Body()), "database unavailable")
	fasthttp.ReleaseResponse(response)
}
