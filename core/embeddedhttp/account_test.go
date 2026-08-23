package embeddedhttp

import (
	"context"
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
)

func TestScopedAccountKeepsSecretsRequestLocal(t *testing.T) {
	t.Parallel()

	account, err := NewScopedAccount([]ProviderSpec{{Provider: schemas.OpenAI}, {Provider: schemas.Anthropic}})
	require.NoError(t, err)
	providers, err := account.GetConfiguredProviders()
	require.NoError(t, err)
	require.Equal(t, []schemas.ModelProvider{schemas.Anthropic, schemas.OpenAI}, providers)

	_, err = account.GetKeysForProvider(context.Background(), schemas.OpenAI)
	require.Error(t, err)

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	bindRequestKeys(ctx, map[schemas.ModelProvider][]schemas.Key{
		schemas.OpenAI: {{ID: "key-1", Value: *schemas.NewSecretVar("secret")}},
	})
	keys, err := account.GetKeysForProvider(ctx, schemas.OpenAI)
	require.NoError(t, err)
	require.Len(t, keys, 1)
	require.Equal(t, "secret", keys[0].Value.GetValue())

	config, err := account.GetConfigForProvider(schemas.OpenAI)
	require.NoError(t, err)
	require.False(t, config.SendBackRawRequest)
	require.False(t, config.SendBackRawResponse)
	require.False(t, config.StoreRawRequestResponse)
}
