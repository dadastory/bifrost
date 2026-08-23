package embeddedhttp

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
)

type lifecycleRecorder struct {
	mu      sync.Mutex
	updates map[schemas.ModelProvider]int
	removes map[schemas.ModelProvider]int
}

func newLifecycleRecorder() *lifecycleRecorder {
	return &lifecycleRecorder{updates: make(map[schemas.ModelProvider]int), removes: make(map[schemas.ModelProvider]int)}
}

func (recorder *lifecycleRecorder) UpdateProvider(provider schemas.ModelProvider) error {
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	recorder.updates[provider]++
	return nil
}

func (recorder *lifecycleRecorder) RemoveProvider(provider schemas.ModelProvider) error {
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	recorder.removes[provider]++
	return nil
}

func TestRuntimeRegistryReusesOnePhysicalProviderRevision(t *testing.T) {
	t.Parallel()
	account, err := NewScopedAccount(nil)
	require.NoError(t, err)
	lifecycle := newLifecycleRecorder()
	registry, err := NewRuntimeRegistry(account, lifecycle)
	require.NoError(t, err)
	spec := RuntimeSpec{ProviderID: "2df28111-cf2a-45f5-96f2-c0ab39ffcb92", Revision: 1, BaseProvider: schemas.OpenAI, BaseURL: "https://one.example/v1", Concurrency: 4}

	var wait sync.WaitGroup
	errors := make(chan error, 32)
	for range 32 {
		wait.Add(1)
		go func() {
			defer wait.Done()
			errors <- registry.Ensure(context.Background(), []RuntimeSpec{spec})
		}()
	}
	wait.Wait()
	close(errors)
	for err := range errors {
		require.NoError(t, err)
	}

	provider := RuntimeProvider(spec.ProviderID)
	require.Equal(t, 1, lifecycle.updates[provider])
	config, err := account.GetConfigForProvider(provider)
	require.NoError(t, err)
	require.Equal(t, schemas.OpenAI, config.CustomProviderConfig.BaseProviderType)
	require.Equal(t, "https://one.example/v1", config.NetworkConfig.BaseURL)
}

func TestRuntimeRegistryKeepsSameKindProvidersIndependentAndFencesRevisions(t *testing.T) {
	t.Parallel()
	account, err := NewScopedAccount(nil)
	require.NoError(t, err)
	lifecycle := newLifecycleRecorder()
	registry, err := NewRuntimeRegistry(account, lifecycle)
	require.NoError(t, err)
	first := RuntimeSpec{ProviderID: "0afea700-206d-41ed-9783-cc307560a669", Revision: 1, BaseProvider: schemas.OpenAI, BaseURL: "https://one.example/v1"}
	second := RuntimeSpec{ProviderID: "41b2758e-96ca-4b9f-8ed5-ae4f2420fabc", Revision: 3, BaseProvider: schemas.OpenAI, BaseURL: "https://two.example/v1"}

	require.NoError(t, registry.Ensure(context.Background(), []RuntimeSpec{first, second}))
	second.Revision = 4
	second.BaseURL = "https://replacement.example/v1/"
	require.NoError(t, registry.Ensure(context.Background(), []RuntimeSpec{second}))
	second.Revision = 3
	require.ErrorIs(t, registry.Ensure(context.Background(), []RuntimeSpec{second}), ErrStaleRuntimeRevision)

	firstProvider, secondProvider := RuntimeProvider(first.ProviderID), RuntimeProvider(second.ProviderID)
	require.NotEqual(t, firstProvider, secondProvider)
	require.Equal(t, 1, lifecycle.updates[firstProvider])
	require.Equal(t, 2, lifecycle.updates[secondProvider])
	config, err := account.GetConfigForProvider(secondProvider)
	require.NoError(t, err)
	require.Equal(t, "https://replacement.example/v1", config.NetworkConfig.BaseURL)
	require.NoError(t, registry.Retire(first.ProviderID))
	require.Equal(t, 1, lifecycle.removes[firstProvider])
	_, err = account.GetConfigForProvider(firstProvider)
	require.Error(t, err)
}

func TestRuntimeRegistryRejectsInvalidOrStaleInput(t *testing.T) {
	t.Parallel()
	account, err := NewScopedAccount(nil)
	require.NoError(t, err)
	registry, err := NewRuntimeRegistry(account, newLifecycleRecorder())
	require.NoError(t, err)
	require.Error(t, registry.Ensure(context.Background(), []RuntimeSpec{{}}))
	require.False(t, errors.Is(registry.Ensure(context.Background(), []RuntimeSpec{{ProviderID: "provider", Revision: 1}}), ErrStaleRuntimeRevision))
}

func TestRuntimeRegistryRetiresOnlyIdleUnleasedProviders(t *testing.T) {
	t.Parallel()
	account, err := NewScopedAccount(nil)
	require.NoError(t, err)
	lifecycle := newLifecycleRecorder()
	registry, err := NewRuntimeRegistry(account, lifecycle)
	require.NoError(t, err)
	now := time.Date(2026, 8, 23, 8, 0, 0, 0, time.UTC)
	registry.now = func() time.Time { return now }
	registry.idleTTL = time.Hour
	registry.maxStates = 2

	first := RuntimeSpec{ProviderID: "6c668568-d17d-4e1e-a352-055a4a651370", Revision: 1, BaseProvider: schemas.OpenAI}
	second := RuntimeSpec{ProviderID: "b4b398fe-ce53-468d-a5f7-38d2a8b37c59", Revision: 1, BaseProvider: schemas.OpenAI}
	third := RuntimeSpec{ProviderID: "1d97ba32-9383-41a5-b11e-dd9c28636dd0", Revision: 1, BaseProvider: schemas.OpenAI}

	releaseFirst, err := registry.Acquire(context.Background(), []RuntimeSpec{first})
	require.NoError(t, err)
	now = now.Add(2 * time.Hour)
	releaseSecond, err := registry.Acquire(context.Background(), []RuntimeSpec{second})
	require.NoError(t, err)
	require.Zero(t, lifecycle.removes[RuntimeProvider(first.ProviderID)], "an in-flight runtime must not be pruned")
	releaseSecond()
	releaseFirst()

	now = now.Add(2 * time.Hour)
	releaseThird, err := registry.Acquire(context.Background(), []RuntimeSpec{third})
	require.NoError(t, err)
	releaseThird()
	require.Equal(t, 1, lifecycle.removes[RuntimeProvider(first.ProviderID)])
	require.Equal(t, 1, lifecycle.removes[RuntimeProvider(second.ProviderID)])
	require.Zero(t, lifecycle.removes[RuntimeProvider(third.ProviderID)])
}
