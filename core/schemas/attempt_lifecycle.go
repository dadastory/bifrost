package schemas

import "time"

// AttemptObservation is the bounded, content-free result of one physical LLM
// provider attempt. It intentionally carries no request, response body, header,
// URL, or provider error text so hosts can persist accounting evidence safely.
type AttemptObservation struct {
	Index      int
	Provider   ModelProvider
	ProviderID string
	Model      string
	Outcome    string
	Usage      *BifrostLLMUsage
	Latency    time.Duration
	ErrorCode  string
}

// AttemptObserver is an optional request-scoped extension for hosts that need
// durable physical-attempt accounting across Bifrost fallbacks. Returning an
// error stops further dispatch so a provider call is never silently omitted
// from the host's accounting authority.
type AttemptObserver interface {
	ObserveAttempt(ctx *BifrostContext, attempt AttemptObservation) error
}
