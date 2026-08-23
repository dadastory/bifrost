package mcptests

import (
	"context"
	"crypto/md5"
	"crypto/rand"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mark3labs/mcp-go/mcp"
	"github.com/mark3labs/mcp-go/server"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
)

var intermittentFixtureCalls atomic.Uint64

func TestHermeticSTDIOClientConfigUsesCurrentTestExecutable(t *testing.T) {
	t.Parallel()

	executable, err := os.Executable()
	require.NoError(t, err)

	for _, fixture := range []string{"test-tools", "temperature", "go-test", "edge-case", "error", "parallel"} {
		fixture := fixture
		t.Run(fixture, func(t *testing.T) {
			t.Parallel()
			config := newHermeticSTDIOClientConfig(t, fixture)
			require.NotNil(t, config.StdioConfig)
			require.Equal(t, executable, config.StdioConfig.Command)
			require.Contains(t, config.StdioConfig.Envs, hermeticMCPFixtureEnv+"="+fixture)

			launchSpec := strings.Join(append([]string{config.StdioConfig.Command}, config.StdioConfig.Args...), " ")
			require.NotContains(t, launchSpec, "examples/mcps")
			require.NotContains(t, launchSpec, "dist/index.js")
		})
	}
}

func newHermeticSTDIOClientConfig(t *testing.T, fixture string) schemas.MCPClientConfig {
	t.Helper()
	return hermeticSTDIOClientConfig(fixture)
}

func serveHermeticMCPFixture(fixture string) error {
	mcpServer := server.NewMCPServer(
		"bifrost-test-"+fixture,
		"1.0.0",
		server.WithToolCapabilities(true),
	)

	switch fixture {
	case "test-tools":
		registerTestToolsFixture(mcpServer)
	case "temperature":
		registerTemperatureFixture(mcpServer)
	case "go-test":
		registerGoTestFixture(mcpServer)
	case "edge-case":
		registerEdgeCaseFixture(mcpServer)
	case "error":
		registerErrorTestFixture(mcpServer)
	case "parallel":
		registerParallelTestFixture(mcpServer)
	default:
		return fmt.Errorf("unknown fixture %q", fixture)
	}

	return server.ServeStdio(mcpServer)
}

func registerTestToolsFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("echo", mcp.WithString("message", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Message string `json:"message"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"message": args.Message}), nil
		},
	)
	registerCalculatorFixture(mcpServer)
	mcpServer.AddTool(
		mcp.NewTool(
			"get_weather",
			mcp.WithString("location", mcp.Required()),
			mcp.WithString("units"),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Location string `json:"location"`
				Units    string `json:"units"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			if args.Units == "" {
				args.Units = "fahrenheit"
			}
			return jsonToolResult(map[string]any{
				"location":    args.Location,
				"temperature": 72,
				"units":       args.Units,
				"condition":   "Partly Cloudy",
			}), nil
		},
	)
	registerDelayFixture(mcpServer)
	registerErrorFixture(mcpServer)
}

func registerTemperatureFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("get_temperature", mcp.WithString("location", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Location string `json:"location"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return mcp.NewToolResultText(fmt.Sprintf("Temperature in %s: 22°C\nCondition: Clear", args.Location)), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("echo", mcp.WithString("text", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Text string `json:"text"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"text": args.Text}), nil
		},
	)
	registerCalculatorFixture(mcpServer)
	registerDelayFixture(mcpServer)
	registerErrorFixture(mcpServer)
}

func registerGoTestFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool(
			"string_transform",
			mcp.WithString("input", mcp.Required()),
			mcp.WithString("operation", mcp.Required()),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Input     string `json:"input"`
				Operation string `json:"operation"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}

			result := args.Input
			switch args.Operation {
			case "uppercase":
				result = strings.ToUpper(args.Input)
			case "lowercase":
				result = strings.ToLower(args.Input)
			case "reverse":
				runes := []rune(args.Input)
				for left, right := 0, len(runes)-1; left < right; left, right = left+1, right-1 {
					runes[left], runes[right] = runes[right], runes[left]
				}
				result = string(runes)
			}

			return jsonToolResult(map[string]any{
				"input":     args.Input,
				"operation": args.Operation,
				"result":    result,
			}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("json_validate", mcp.WithString("json_string", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				JSONString string `json:"json_string"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			var parsed any
			err := json.Unmarshal([]byte(args.JSONString), &parsed)
			result := map[string]any{"valid": err == nil}
			if err != nil {
				result["error"] = err.Error()
			} else {
				result["parsed"] = parsed
			}
			return jsonToolResult(result), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("uuid_generate"),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var value [16]byte
			if _, err := rand.Read(value[:]); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			value[6] = (value[6] & 0x0f) | 0x40
			value[8] = (value[8] & 0x3f) | 0x80
			return jsonToolResult(map[string]any{"uuid": fmt.Sprintf(
				"%08x-%04x-%04x-%04x-%012x",
				value[0:4], value[4:6], value[6:8], value[8:10], value[10:16],
			)}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool(
			"hash",
			mcp.WithString("input", mcp.Required()),
			mcp.WithString("algorithm", mcp.Required(), mcp.Enum("md5", "sha256", "sha512")),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Input     string `json:"input"`
				Algorithm string `json:"algorithm"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			var digest string
			switch args.Algorithm {
			case "md5":
				sum := md5.Sum([]byte(args.Input))
				digest = hex.EncodeToString(sum[:])
			case "sha256":
				sum := sha256.Sum256([]byte(args.Input))
				digest = hex.EncodeToString(sum[:])
			case "sha512":
				sum := sha512.Sum512([]byte(args.Input))
				digest = hex.EncodeToString(sum[:])
			default:
				return mcp.NewToolResultError("unsupported hash algorithm"), nil
			}
			return jsonToolResult(map[string]any{"input": args.Input, "algorithm": args.Algorithm, "hash": digest}), nil
		},
	)
	registerCodecFixture(mcpServer, "encode")
	registerCodecFixture(mcpServer, "decode")
}

func registerCodecFixture(mcpServer *server.MCPServer, operation string) {
	mcpServer.AddTool(
		mcp.NewTool(
			operation,
			mcp.WithString("input", mcp.Required()),
			mcp.WithString("encoding", mcp.Required(), mcp.Enum("base64", "hex", "url")),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Input    string `json:"input"`
				Encoding string `json:"encoding"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}

			result := args.Input
			var err error
			if operation == "encode" {
				switch args.Encoding {
				case "base64":
					result = base64.StdEncoding.EncodeToString([]byte(args.Input))
				case "hex":
					result = hex.EncodeToString([]byte(args.Input))
				case "url":
					result = url.QueryEscape(args.Input)
				}
			} else {
				var decoded []byte
				switch args.Encoding {
				case "base64":
					decoded, err = base64.StdEncoding.DecodeString(args.Input)
				case "hex":
					decoded, err = hex.DecodeString(args.Input)
				case "url":
					result, err = url.QueryUnescape(args.Input)
				}
				if decoded != nil {
					result = string(decoded)
				}
			}
			if err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"input": args.Input, "encoding": args.Encoding, "result": result}), nil
		},
	)
}

func registerEdgeCaseFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("return_unicode", mcp.WithString("type", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Type string `json:"type"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			text := "Hello 👋 World 🌍! Testing emoji: 🎉 🚀 💻 ❤️ 🔥"
			return jsonToolResult(map[string]any{"type": args.Type, "text": text, "length": len([]rune(text))}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool(
			"return_binary",
			mcp.WithNumber("size", mcp.Required()),
			mcp.WithString("encoding", mcp.Required()),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Size     int    `json:"size"`
				Encoding string `json:"encoding"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			data := make([]byte, args.Size)
			for index := range data {
				data[index] = byte(index % 256)
			}
			encoded := base64.StdEncoding.EncodeToString(data)
			if args.Encoding == "hex" {
				encoded = hex.EncodeToString(data)
			}
			return jsonToolResult(map[string]any{"size": args.Size, "encoding": args.Encoding, "data": encoded}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("return_null"),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{
				"empty_string": "",
				"empty_array":  []any{},
				"empty_object": map[string]any{},
				"null_value":   nil,
				"zero":         0,
				"false":        false,
			}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("return_nested_structure", mcp.WithNumber("depth", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Depth int `json:"depth"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"depth": args.Depth, "data": nestedFixture(args.Depth)}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("return_special_chars"),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{
				"quotes":      `"double" and 'single'`,
				"backslashes": `C:\\fixture\\path`,
				"newlines":    "first\nsecond",
				"tabs":        "first\tsecond",
				"unicode":     "闪云",
				"mixed":       "quote=\" tab=\t slash=\\",
			}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("return_large_payload", mcp.WithNumber("size_kb", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				SizeKB int `json:"size_kb"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			items := []map[string]any{{"id": 1, "payload": strings.Repeat("x", args.SizeKB*1024)}}
			return jsonToolResult(map[string]any{
				"requested_size_kb": args.SizeKB,
				"item_count":        len(items),
				"items":             items,
			}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("unicode_tool", mcp.WithString("id"), mcp.WithBoolean("include_emojis"), mcp.WithBoolean("include_rtl")),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{"unicode_text": "Ω 中文 العربية 😀"}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("deeply_nested", mcp.WithString("id"), mcp.WithNumber("depth", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Depth int `json:"depth"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"depth": args.Depth, "data": nestedFixture(args.Depth)}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("empty_response", mcp.WithString("id"), mcp.WithString("type")),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{"data": map[string]any{}}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("null_fields", mcp.WithString("id"), mcp.WithNumber("null_count", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				NullCount int `json:"null_count"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			result := make(map[string]any, args.NullCount)
			for index := 0; index < args.NullCount; index++ {
				result[fmt.Sprintf("null_field_%d", index)] = nil
			}
			return jsonToolResult(result), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("special_chars", mcp.WithString("id"), mcp.WithString("char_type")),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{"text": `quotes "double" and backslashes C:\fixture\path`}), nil
		},
	)
}

func nestedFixture(depth int) map[string]any {
	root := map[string]any{"level": 0}
	cursor := root
	for level := 1; level <= depth; level++ {
		child := map[string]any{"level": level}
		cursor["child"] = child
		cursor = child
	}
	return root
}

func registerErrorTestFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("return_error", mcp.WithString("error_type", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				ErrorType string `json:"error_type"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return mcp.NewToolResultText(strings.ToUpper(args.ErrorType[:1]) + args.ErrorType[1:] + " error"), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("return_malformed_json"),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return mcp.NewToolResultText(`{"incomplete":`), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("timeout_after", mcp.WithNumber("seconds", mcp.Required())),
		func(ctx context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Seconds float64 `json:"seconds"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			if err := waitFixtureDuration(ctx, time.Duration(args.Seconds*float64(time.Second))); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"delayed_seconds": args.Seconds}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("intermittent_fail", mcp.WithString("id"), mcp.WithNumber("fail_rate", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				ID       string  `json:"id"`
				FailRate float64 `json:"fail_rate"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			shouldFail := args.FailRate >= 100
			if args.FailRate > 0 && args.FailRate < 100 {
				// Deterministic distribution keeps the upstream rate assertions
				// stable while preserving the requested percentage semantics.
				bucket := (intermittentFixtureCalls.Add(1) * 37) % 100
				shouldFail = float64(bucket) < args.FailRate
			}
			if shouldFail {
				return mcp.NewToolResultError(fmt.Sprintf("Intermittent failure error (fail_rate: %.1f%%)", args.FailRate)), nil
			}
			return jsonToolResult(map[string]any{"id": args.ID, "fail_rate": args.FailRate, "success": true}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("memory_intensive", mcp.WithNumber("size_mb", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				SizeMB int `json:"size_mb"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{
				"allocated_mb":    args.SizeMB,
				"allocated_bytes": args.SizeMB * 1024 * 1024,
				"checksum":        fmt.Sprintf("fixture-%d", args.SizeMB),
				"message":         "fixture allocation simulated",
			}), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("network_error", mcp.WithString("id"), mcp.WithString("error_type", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				ErrorType string `json:"error_type"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return mcp.NewToolResultError("network " + args.ErrorType + " error"), nil
		},
	)
	mcpServer.AddTool(
		mcp.NewTool("large_payload", mcp.WithString("id"), mcp.WithNumber("size_kb", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				SizeKB int `json:"size_kb"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return jsonToolResult(map[string]any{"size_kb": args.SizeKB, "payload": strings.Repeat("x", args.SizeKB*1024)}), nil
		},
	)
}

func registerParallelTestFixture(mcpServer *server.MCPServer) {
	for _, operation := range []struct {
		name  string
		delay time.Duration
	}{
		{name: "fast_operation", delay: 10 * time.Millisecond},
		{name: "medium_operation", delay: 110 * time.Millisecond},
		{name: "slow_operation", delay: 510 * time.Millisecond},
		{name: "very_slow_operation", delay: 1010 * time.Millisecond},
	} {
		operation := operation
		mcpServer.AddTool(
			mcp.NewTool(operation.name),
			func(ctx context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
				if err := waitFixtureDuration(ctx, operation.delay); err != nil {
					return mcp.NewToolResultError(err.Error()), nil
				}
				return jsonToolResult(map[string]any{
					"operation":  strings.TrimSuffix(operation.name, "_operation"),
					"elapsed_ms": float64(operation.delay.Milliseconds()),
				}), nil
			},
		)
	}
	mcpServer.AddTool(
		mcp.NewTool("return_timestamp"),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return jsonToolResult(map[string]any{"timestamp": time.Now().UnixMilli()}), nil
		},
	)
	for _, operation := range []struct {
		name  string
		delay time.Duration
	}{
		{name: "fast_tool_1", delay: 10 * time.Millisecond},
		{name: "fast_tool_2", delay: 10 * time.Millisecond},
		{name: "medium_tool_1", delay: 110 * time.Millisecond},
		{name: "slow_tool_1", delay: 510 * time.Millisecond},
	} {
		operation := operation
		mcpServer.AddTool(
			mcp.NewTool(operation.name, mcp.WithString("id", mcp.Required())),
			func(ctx context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
				var args struct {
					ID string `json:"id"`
				}
				if err := request.BindArguments(&args); err != nil {
					return mcp.NewToolResultError(err.Error()), nil
				}
				if err := waitFixtureDuration(ctx, operation.delay); err != nil {
					return mcp.NewToolResultError(err.Error()), nil
				}
				return jsonToolResult(map[string]any{
					"tool":     operation.name,
					"id":       args.ID,
					"delay_ms": operation.delay.Milliseconds(),
				}), nil
			},
		)
	}
}

func waitFixtureDuration(ctx context.Context, duration time.Duration) error {
	timer := time.NewTimer(duration)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func registerCalculatorFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool(
			"calculator",
			mcp.WithString("operation", mcp.Required(), mcp.Enum("add", "subtract", "multiply", "divide")),
			mcp.WithNumber("x", mcp.Required()),
			mcp.WithNumber("y", mcp.Required()),
		),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Operation string  `json:"operation"`
				X         float64 `json:"x"`
				Y         float64 `json:"y"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}

			var result float64
			switch args.Operation {
			case "add":
				result = args.X + args.Y
			case "subtract":
				result = args.X - args.Y
			case "multiply":
				result = args.X * args.Y
			case "divide":
				if args.Y == 0 {
					return mcp.NewToolResultError("division by zero"), nil
				}
				result = args.X / args.Y
			default:
				return mcp.NewToolResultError("unsupported operation"), nil
			}
			return jsonToolResult(map[string]any{"result": result}), nil
		},
	)
}

func registerDelayFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("delay", mcp.WithNumber("seconds", mcp.Required())),
		func(ctx context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Seconds float64 `json:"seconds"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			delay := time.Duration(args.Seconds * float64(time.Second))
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-ctx.Done():
				return mcp.NewToolResultError(ctx.Err().Error()), nil
			case <-timer.C:
				return jsonToolResult(map[string]any{"delayed_seconds": args.Seconds}), nil
			}
		},
	)
}

func registerErrorFixture(mcpServer *server.MCPServer) {
	mcpServer.AddTool(
		mcp.NewTool("throw_error", mcp.WithString("error_message", mcp.Required())),
		func(_ context.Context, request mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			var args struct {
				Message string `json:"error_message"`
			}
			if err := request.BindArguments(&args); err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return mcp.NewToolResultError(args.Message), nil
		},
	)
}

func jsonToolResult(value any) *mcp.CallToolResult {
	payload, err := json.Marshal(value)
	if err != nil {
		return mcp.NewToolResultError(err.Error())
	}
	return mcp.NewToolResultText(string(payload))
}
