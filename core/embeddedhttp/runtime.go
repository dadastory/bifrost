package embeddedhttp

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
)

var ErrStaleRuntimeRevision = errors.New("stale provider runtime revision")

type UpstreamFormat string

const (
	UpstreamFormatProviderNative  UpstreamFormat = "provider_native"
	UpstreamFormatAnthropic       UpstreamFormat = "anthropic"
	UpstreamFormatOpenAIChat      UpstreamFormat = "openai_chat"
	UpstreamFormatOpenAIResponses UpstreamFormat = "openai_responses"
)

func (format UpstreamFormat) Valid() bool {
	return format == UpstreamFormatProviderNative || format == UpstreamFormatAnthropic || format == UpstreamFormatOpenAIChat || format == UpstreamFormatOpenAIResponses
}

type ProviderLifecycle interface {
	UpdateProvider(schemas.ModelProvider) error
	RemoveProvider(schemas.ModelProvider) error
}

// RuntimeSpec contains the non-secret, revisioned physical provider settings
// required to reuse one Bifrost runtime across requests.
type RuntimeSpec struct {
	ProviderID     string
	Revision       int64
	BaseProvider   schemas.ModelProvider
	UpstreamFormat UpstreamFormat
	BaseURL        string
	Concurrency    int
}

type runtimeState struct {
	mu       sync.Mutex
	revision int64
	leases   int
	lastUsed time.Time
	retired  bool
}

// RuntimeRegistry serializes updates per physical provider while allowing
// unrelated providers to initialize concurrently. Bifrost owns graceful
// in-flight handoff; the registry owns revision fencing and account projection.
type RuntimeRegistry struct {
	account   *ScopedAccount
	lifecycle ProviderLifecycle
	mu        sync.Mutex
	states    map[schemas.ModelProvider]*runtimeState
	now       func() time.Time
	idleTTL   time.Duration
	maxStates int
}

func NewRuntimeRegistry(account *ScopedAccount, lifecycle ProviderLifecycle) (*RuntimeRegistry, error) {
	if account == nil || lifecycle == nil {
		return nil, fmt.Errorf("provider runtime dependencies are unavailable")
	}
	return &RuntimeRegistry{
		account: account, lifecycle: lifecycle, states: make(map[schemas.ModelProvider]*runtimeState),
		now: time.Now, idleTTL: 15 * time.Minute, maxStates: 256,
	}, nil
}

func RuntimeProvider(providerID string) schemas.ModelProvider {
	return schemas.ModelProvider("flashyun-" + strings.ReplaceAll(providerID, "-", ""))
}

// RuntimeProviderForFormat returns the stable Bifrost identity for one
// physical provider and one wire protocol. A single provider can expose
// manually configured models through different compatible protocols, so the
// wire format is part of the runtime identity rather than mutable shared
// state.
func RuntimeProviderForFormat(providerID string, format UpstreamFormat) schemas.ModelProvider {
	return schemas.ModelProvider(fmt.Sprintf("%s-%s", RuntimeProvider(providerID), strings.ReplaceAll(string(format), "_", "-")))
}

func (registry *RuntimeRegistry) Ensure(ctx context.Context, specs []RuntimeSpec) error {
	release, err := registry.Acquire(ctx, specs)
	if err == nil {
		release()
	}
	return err
}

// Acquire initializes each physical runtime exactly once per revision and
// leases it until the returned release function is called. Idle pruning never
// removes a runtime that is serving an in-flight request.
func (registry *RuntimeRegistry) Acquire(_ context.Context, specs []RuntimeSpec) (func(), error) {
	leased := make([]*runtimeState, 0, len(specs))
	seen := make(map[schemas.ModelProvider]struct{}, len(specs))
	for _, spec := range specs {
		provider, state, err := registry.ensure(spec)
		if err != nil {
			registry.release(leased)
			return nil, err
		}
		if _, exists := seen[provider]; exists {
			continue
		}
		seen[provider] = struct{}{}
		state.mu.Lock()
		if state.retired {
			state.mu.Unlock()
			registry.release(leased)
			return registry.Acquire(context.Background(), specs)
		}
		state.leases++
		state.mu.Unlock()
		leased = append(leased, state)
	}
	registry.pruneIdle()
	var once sync.Once
	return func() { once.Do(func() { registry.release(leased) }) }, nil
}

func (registry *RuntimeRegistry) ensure(spec RuntimeSpec) (schemas.ModelProvider, *runtimeState, error) {
	if strings.TrimSpace(spec.ProviderID) == "" || spec.Revision < 1 || spec.BaseProvider == "" || !spec.UpstreamFormat.Valid() {
		return "", nil, fmt.Errorf("invalid provider runtime specification")
	}
	provider := RuntimeProviderForFormat(spec.ProviderID, spec.UpstreamFormat)
	for {
		registry.mu.Lock()
		state := registry.states[provider]
		if state == nil {
			state = &runtimeState{lastUsed: registry.now()}
			registry.states[provider] = state
		}
		registry.mu.Unlock()

		state.mu.Lock()
		if state.retired {
			state.mu.Unlock()
			continue
		}
		if spec.Revision < state.revision {
			state.mu.Unlock()
			return "", nil, ErrStaleRuntimeRevision
		}
		if spec.Revision == state.revision {
			state.mu.Unlock()
			return provider, state, nil
		}
		concurrency := spec.Concurrency
		if concurrency < 1 {
			concurrency = 8
		}
		baseProvider, allowedRequests := runtimeProtocolConfig(spec.BaseProvider, spec.UpstreamFormat)
		config := schemas.ProviderConfig{
			NetworkConfig:            schemas.NetworkConfig{BaseURL: strings.TrimRight(strings.TrimSpace(spec.BaseURL), "/"), AllowPrivateNetwork: true},
			ConcurrencyAndBufferSize: schemas.ConcurrencyAndBufferSize{Concurrency: concurrency, BufferSize: concurrency * 4},
			CustomProviderConfig:     &schemas.CustomProviderConfig{BaseProviderType: baseProvider, AllowedRequests: allowedRequests},
		}
		if err := registry.account.UpsertProvider(ProviderSpec{Provider: provider, Config: config}); err != nil {
			state.mu.Unlock()
			return "", nil, err
		}
		if err := registry.lifecycle.UpdateProvider(provider); err != nil {
			if state.revision == 0 {
				registry.account.RemoveProvider(provider)
			}
			state.mu.Unlock()
			return "", nil, fmt.Errorf("initialize provider runtime: %w", err)
		}
		state.revision = spec.Revision
		state.lastUsed = registry.now()
		state.mu.Unlock()
		return provider, state, nil
	}
}

func runtimeProtocolConfig(nativeProvider schemas.ModelProvider, format UpstreamFormat) (schemas.ModelProvider, *schemas.AllowedRequests) {
	switch format {
	case UpstreamFormatProviderNative:
		return nativeProvider, nil
	case UpstreamFormatAnthropic:
		return schemas.Anthropic, &schemas.AllowedRequests{ListModels: true, Responses: true, ResponsesStream: true, CountTokens: true}
	case UpstreamFormatOpenAIResponses:
		return schemas.OpenAI, &schemas.AllowedRequests{ListModels: true, Responses: true, ResponsesStream: true, CountTokens: true,
			Embedding: true, Rerank: true}
	case UpstreamFormatOpenAIChat:
		return schemas.OpenAI, &schemas.AllowedRequests{ListModels: true, ChatCompletion: true, ChatCompletionStream: true,
			Embedding: true, Rerank: true}
	default:
		return "", nil
	}
}

func AnthropicEndpointPreference(format UpstreamFormat, nativeDefault bool) (bool, error) {
	switch format {
	case UpstreamFormatProviderNative:
		return nativeDefault, nil
	case UpstreamFormatAnthropic:
		return true, nil
	case UpstreamFormatOpenAIChat, UpstreamFormatOpenAIResponses:
		return false, nil
	default:
		return false, fmt.Errorf("invalid provider wire format")
	}
}

func (registry *RuntimeRegistry) release(states []*runtimeState) {
	for _, state := range states {
		state.mu.Lock()
		if state.leases > 0 {
			state.leases--
		}
		state.lastUsed = registry.now()
		state.mu.Unlock()
	}
}

func (registry *RuntimeRegistry) pruneIdle() {
	registry.mu.Lock()
	type candidate struct {
		provider schemas.ModelProvider
		state    *runtimeState
		lastUsed time.Time
	}
	states := make([]candidate, 0, len(registry.states))
	for provider, state := range registry.states {
		states = append(states, candidate{provider: provider, state: state})
	}
	stateCount := len(registry.states)
	registry.mu.Unlock()
	candidates := make([]candidate, 0, len(states))
	for _, candidate := range states {
		state := candidate.state
		state.mu.Lock()
		if state.leases == 0 && !state.retired {
			candidate.lastUsed = state.lastUsed
			candidates = append(candidates, candidate)
		}
		state.mu.Unlock()
	}
	slices.SortFunc(candidates, func(left, right candidate) int { return left.lastUsed.Compare(right.lastUsed) })
	for _, candidate := range candidates {
		if stateCount <= registry.maxStates && registry.now().Sub(candidate.lastUsed) < registry.idleTTL {
			continue
		}
		if registry.retireState(candidate.provider, candidate.state, true) {
			stateCount--
		}
	}
}

func (registry *RuntimeRegistry) retireState(provider schemas.ModelProvider, state *runtimeState, idleOnly bool) bool {
	state.mu.Lock()
	defer state.mu.Unlock()
	if state.retired || idleOnly && state.leases != 0 {
		return false
	}
	registry.mu.Lock()
	if registry.states[provider] != state {
		registry.mu.Unlock()
		return false
	}
	state.retired = true
	delete(registry.states, provider)
	registry.mu.Unlock()
	if err := registry.lifecycle.RemoveProvider(provider); err != nil {
		state.retired = false
		registry.mu.Lock()
		if registry.states[provider] == nil {
			registry.states[provider] = state
		}
		registry.mu.Unlock()
		return false
	}
	registry.account.RemoveProvider(provider)
	return true
}

func (registry *RuntimeRegistry) Retire(providerID string) error {
	baseProvider := string(RuntimeProvider(providerID))
	registry.mu.Lock()
	targets := make(map[schemas.ModelProvider]*runtimeState)
	for provider, state := range registry.states {
		name := string(provider)
		if name == baseProvider || strings.HasPrefix(name, baseProvider+"-") {
			targets[provider] = state
		}
	}
	registry.mu.Unlock()
	for provider, state := range targets {
		if !registry.retireState(provider, state, false) {
			return fmt.Errorf("retire provider runtime")
		}
	}
	return nil
}
