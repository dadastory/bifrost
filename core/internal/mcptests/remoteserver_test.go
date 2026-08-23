package mcptests

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	markmcp "github.com/mark3labs/mcp-go/mcp"
	"github.com/mark3labs/mcp-go/server"
)

// TestMain owns every MCP transport used by ordinary package verification.
// STDIO clients re-exec this test binary and dispatch to a fixture before
// m.Run. HTTP and SSE clients use in-process httptest servers. No test needs a
// prebuilt example binary, Node/npm, a fixed port, Docker, or a hosted MCP.
func TestMain(m *testing.M) {
	if fixture := os.Getenv(hermeticMCPFixtureEnv); fixture != "" {
		if err := serveHermeticMCPFixture(fixture); err != nil {
			log.Printf("mcptests: hermetic STDIO fixture %q failed: %v", fixture, err)
			os.Exit(1)
		}
		os.Exit(0)
	}

	stop, err := startRemoteTestServer()
	if err != nil {
		log.Printf("mcptests: start hermetic remote transports: %v", err)
		os.Exit(1)
	}

	code := m.Run()
	stop()
	os.Exit(code)
}

// startRemoteTestServer starts process-local HTTP and SSE fixtures and exports
// their ephemeral URLs. MCP_USE_REMOTE=1 is an explicit integration-test
// escape hatch; ordinary verification always uses the hermetic servers.
func startRemoteTestServer() (func(), error) {
	if os.Getenv("MCP_USE_REMOTE") == "1" {
		return func() {}, nil
	}

	for _, key := range []string{EnvMCPHTTPServerURL, EnvMCPSSEServerURL, EnvMCPHTTPHeaders, EnvMCPSSEHeaders} {
		if err := os.Unsetenv(key); err != nil {
			return nil, fmt.Errorf("clear inherited %s: %w", key, err)
		}
	}

	httpFixture := server.NewStreamableHTTPServer(newRemoteMCPFixture(), server.WithEndpointPath("/mcp"))
	httpServer := httptest.NewServer(httpFixture)
	sseServer := server.NewTestServer(
		newRemoteMCPFixture(),
		server.WithSSEEndpoint("/sse"),
		server.WithMessageEndpoint("/message"),
	)

	stop := func() {
		httpServer.Close()
		sseServer.Close()
	}
	if err := os.Setenv(EnvMCPHTTPServerURL, httpServer.URL+"/mcp"); err != nil {
		stop()
		return nil, fmt.Errorf("set %s: %w", EnvMCPHTTPServerURL, err)
	}
	if err := os.Setenv(EnvMCPSSEServerURL, sseServer.URL+"/sse"); err != nil {
		stop()
		return nil, fmt.Errorf("set %s: %w", EnvMCPSSEServerURL, err)
	}

	return stop, nil
}

func newRemoteMCPFixture() *server.MCPServer {
	fixture := server.NewMCPServer("remote-test-server", "1.0.0", server.WithToolCapabilities(true))
	fixture.AddTool(
		markmcp.NewTool("echo", markmcp.WithString("message", markmcp.Required())),
		func(_ context.Context, request markmcp.CallToolRequest) (*markmcp.CallToolResult, error) {
			message, err := request.RequireString("message")
			if err != nil {
				return markmcp.NewToolResultError(err.Error()), nil
			}
			return remoteJSONResult(map[string]any{"echoed": message})
		},
	)
	fixture.AddTool(
		markmcp.NewTool(
			"add",
			markmcp.WithNumber("a", markmcp.Required()),
			markmcp.WithNumber("b", markmcp.Required()),
		),
		func(_ context.Context, request markmcp.CallToolRequest) (*markmcp.CallToolResult, error) {
			a, err := request.RequireFloat("a")
			if err != nil {
				return markmcp.NewToolResultError(err.Error()), nil
			}
			b, err := request.RequireFloat("b")
			if err != nil {
				return markmcp.NewToolResultError(err.Error()), nil
			}
			return remoteJSONResult(map[string]any{"sum": a + b})
		},
	)
	fixture.AddTool(
		markmcp.NewTool("greet", markmcp.WithString("name", markmcp.Required())),
		func(_ context.Context, request markmcp.CallToolRequest) (*markmcp.CallToolResult, error) {
			name, err := request.RequireString("name")
			if err != nil {
				return markmcp.NewToolResultError(err.Error()), nil
			}
			return remoteJSONResult(map[string]any{"greeting": "Hello, " + strings.TrimSpace(name) + "!"})
		},
	)
	return fixture
}

func remoteJSONResult(value map[string]any) (*markmcp.CallToolResult, error) {
	payload, err := json.Marshal(value)
	if err != nil {
		return markmcp.NewToolResultError(err.Error()), nil
	}
	return markmcp.NewToolResultText(string(payload)), nil
}
