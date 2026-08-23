package embeddedhttp

import (
	"context"
	"fmt"
	"slices"
	"sync"

	"github.com/maximhq/bifrost/core/schemas"
)

type requestKeysContextKey struct{}

// ProviderSpec is an admitted physical provider implementation. It contains no
// tenant credential; credentials are bound to one request after authorization.
type ProviderSpec struct {
	Provider schemas.ModelProvider
	Config   schemas.ProviderConfig
}

// ScopedAccount is a Bifrost Account implementation whose provider engines are
// initialized once while tenant credentials remain request scoped.
type ScopedAccount struct {
	mu        sync.RWMutex
	providers []schemas.ModelProvider
	configs   map[schemas.ModelProvider]schemas.ProviderConfig
}

func NewScopedAccount(specs []ProviderSpec) (*ScopedAccount, error) {
	account := &ScopedAccount{
		providers: make([]schemas.ModelProvider, 0, len(specs)),
		configs:   make(map[schemas.ModelProvider]schemas.ProviderConfig, len(specs)),
	}
	for _, spec := range specs {
		if spec.Provider == "" {
			return nil, fmt.Errorf("provider must not be empty")
		}
		if _, exists := account.configs[spec.Provider]; exists {
			return nil, fmt.Errorf("provider %q is duplicated", spec.Provider)
		}
		config := spec.Config
		config.SendBackRawRequest = false
		config.SendBackRawResponse = false
		config.StoreRawRequestResponse = false
		config.CheckAndSetDefaults()
		account.providers = append(account.providers, spec.Provider)
		account.configs[spec.Provider] = config
	}
	slices.Sort(account.providers)
	return account, nil
}

func (account *ScopedAccount) GetConfiguredProviders() ([]schemas.ModelProvider, error) {
	account.mu.RLock()
	defer account.mu.RUnlock()
	return slices.Clone(account.providers), nil
}

func (*ScopedAccount) GetKeysForProvider(ctx context.Context, provider schemas.ModelProvider) ([]schemas.Key, error) {
	keysByProvider, ok := ctx.Value(requestKeysContextKey{}).(map[schemas.ModelProvider][]schemas.Key)
	if !ok {
		return nil, fmt.Errorf("request-scoped provider keys are unavailable")
	}
	keys := keysByProvider[provider]
	if len(keys) == 0 {
		return nil, fmt.Errorf("request-scoped provider key is unavailable")
	}
	return slices.Clone(keys), nil
}

func (account *ScopedAccount) GetConfigForProvider(provider schemas.ModelProvider) (*schemas.ProviderConfig, error) {
	account.mu.RLock()
	defer account.mu.RUnlock()
	config, ok := account.configs[provider]
	if !ok {
		return nil, fmt.Errorf("provider %q is not admitted", provider)
	}
	copy := config
	copy.NetworkConfig.ExtraHeaders = cloneStringMap(config.NetworkConfig.ExtraHeaders)
	copy.NetworkConfig.BetaHeaderOverrides = cloneBoolMap(config.NetworkConfig.BetaHeaderOverrides)
	return &copy, nil
}

// UpsertProvider publishes a provider configuration for Bifrost's existing
// lifecycle APIs. Tenant credentials must not be included in the configuration.
func (account *ScopedAccount) UpsertProvider(spec ProviderSpec) error {
	if spec.Provider == "" {
		return fmt.Errorf("provider must not be empty")
	}
	config := sanitizeProviderConfig(spec.Config)
	account.mu.Lock()
	defer account.mu.Unlock()
	if _, exists := account.configs[spec.Provider]; !exists {
		account.providers = append(account.providers, spec.Provider)
		slices.Sort(account.providers)
	}
	account.configs[spec.Provider] = config
	return nil
}

// RemoveProvider removes only the account projection. The caller must first
// retire the corresponding Bifrost runtime so no new request can select it.
func (account *ScopedAccount) RemoveProvider(provider schemas.ModelProvider) {
	account.mu.Lock()
	defer account.mu.Unlock()
	delete(account.configs, provider)
	account.providers = slices.DeleteFunc(account.providers, func(candidate schemas.ModelProvider) bool {
		return candidate == provider
	})
}

func sanitizeProviderConfig(config schemas.ProviderConfig) schemas.ProviderConfig {
	config.SendBackRawRequest = false
	config.SendBackRawResponse = false
	config.StoreRawRequestResponse = false
	config.CheckAndSetDefaults()
	return config
}

func bindRequestKeys(ctx *schemas.BifrostContext, keys map[schemas.ModelProvider][]schemas.Key) {
	copy := make(map[schemas.ModelProvider][]schemas.Key, len(keys))
	for provider, providerKeys := range keys {
		copy[provider] = slices.Clone(providerKeys)
	}
	ctx.SetValue(requestKeysContextKey{}, copy)
}

func cloneStringMap(source map[string]string) map[string]string {
	if source == nil {
		return nil
	}
	clone := make(map[string]string, len(source))
	for key, value := range source {
		clone[key] = value
	}
	return clone
}

func cloneBoolMap(source map[string]bool) map[string]bool {
	if source == nil {
		return nil
	}
	clone := make(map[string]bool, len(source))
	for key, value := range source {
		clone[key] = value
	}
	return clone
}
