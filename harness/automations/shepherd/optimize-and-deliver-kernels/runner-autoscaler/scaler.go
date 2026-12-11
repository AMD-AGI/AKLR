package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"log/slog"
	"sort"
	"time"

	"github.com/actions/scaleset"
)

// Runners registers one-time runners with GitHub and removes them.
type Runners interface {
	Register(ctx context.Context, name string) (registration string, err error)
	Remove(ctx context.Context, name string) error
}

// Jobs takes the jobs GitHub offers the scale set.
type Jobs interface {
	AcquireJobs(ctx context.Context, requestIDs []int64) ([]int64, error)
}

// Pods are the scale set's pods on SaFE: one pod runs one runner, which takes one campaign.
type Pods interface {
	List(ctx context.Context) ([]Pod, error)
	Start(ctx context.Context, name, registration string) (Pod, error)
	Delete(ctx context.Context, pod Pod) error
}

// Pod is one SaFE workload. Its Name is its runner's name on GitHub.
type Pod struct {
	ID        string
	Name      string
	Workspace string
	Phase     string
	Message   string
}

func (p Pod) Ended() bool {
	return p.Phase == "Succeeded" || p.Phase == "Failed" || p.Phase == "Stopped"
}
func (p Pod) Pending() bool { return !p.Ended() && p.Phase != "Running" }

// settle is how long a pod SaFE's list lacks still counts as there: a list may lag behind a start.
const settle = 2 * time.Minute

// Scaler keeps one pod per job GitHub has assigned to the scale set, up to Most. SaFE's list of pods is
// its state: it remembers only the job count, and when it last knew of each pod, to notice one that
// vanished.
type Scaler struct {
	Name    string // the pods' and runners' names start with it
	Runners Runners
	Jobs    Jobs
	Pods    Pods
	Most    int
	Logger  *slog.Logger
	Now     func() time.Time

	assigned int
	seen     map[string]time.Time
	ended    map[string]bool // the ended pods whose runner is off GitHub
}

// Scale is called by the listener once per poll, with a nil message when nothing happened.
func (s *Scaler) Scale(ctx context.Context, message *scaleset.RunnerScaleSetMessage) error {
	if message != nil {
		if len(message.JobAvailableMessages) > 0 {
			ids := make([]int64, 0, len(message.JobAvailableMessages))
			for _, job := range message.JobAvailableMessages {
				ids = append(ids, job.RunnerRequestID)
			}
			if _, err := s.Jobs.AcquireJobs(ctx, ids); err != nil {
				return fmt.Errorf("jobs could not be acquired: %w", err)
			}
		}
		if message.Statistics != nil {
			s.assigned = message.Statistics.TotalAssignedJobs
		}
	}
	if err := s.reconcile(ctx); err != nil {
		s.Logger.Error("the pods could not be reconciled; the next poll tries again", "error", err)
	}
	return nil
}

func (s *Scaler) reconcile(ctx context.Context) error {
	pods, err := s.Pods.List(ctx)
	if err != nil {
		return err
	}
	now := time.Now()
	if s.Now != nil {
		now = s.Now()
	}
	if s.seen == nil {
		s.seen = map[string]time.Time{}
	}
	// A pod that ended, or that SaFE no longer lists, took its runner with it. What GitHub does not
	// remove stays for the next poll. The ended pod itself stays on SaFE, with its log.
	var alive []Pod
	listed, ended := map[string]bool{}, map[string]bool{}
	for _, pod := range pods {
		listed[pod.Name] = true
		if !pod.Ended() {
			alive = append(alive, pod)
			s.seen[pod.Name] = now
			continue
		}
		delete(s.seen, pod.Name)
		ended[pod.Name] = s.ended[pod.Name] || s.remove(ctx, pod.Name, "its pod ended: "+pod.Phase+" "+pod.Message)
	}
	s.ended = ended
	count := len(alive)
	for name, last := range s.seen {
		switch {
		case listed[name]:
		case now.Sub(last) < settle:
			count++
		case s.remove(ctx, name, "its pod is gone"):
			delete(s.seen, name)
		}
	}

	// More pods than jobs: a pod is withdrawn when GitHub lets its runner go, which it does not while the
	// runner has a campaign. The running pods are asked first: one whose campaign just ended is the one
	// to go, not one that still waits for a GPU and has a job waiting for it.
	want := min(s.assigned, s.Most)
	sort.SliceStable(alive, func(i, j int) bool { return !alive[i].Pending() && alive[j].Pending() })
	for _, pod := range alive {
		if count <= want {
			break
		}
		if s.remove(ctx, pod.Name, "no job waits for it") {
			if err := s.Pods.Delete(ctx, pod); err != nil {
				return err
			}
			delete(s.seen, pod.Name)
			count--
		}
	}
	for ; count < want; count++ {
		if err := s.start(ctx, now); err != nil {
			return err
		}
	}
	return nil
}

func (s *Scaler) start(ctx context.Context, now time.Time) error {
	suffix := make([]byte, 4)
	if _, err := rand.Read(suffix); err != nil {
		return err
	}
	name := s.Name + "-" + hex.EncodeToString(suffix)
	registration, err := s.Runners.Register(ctx, name)
	if err != nil {
		return fmt.Errorf("no registration: %w", err)
	}
	pod, err := s.Pods.Start(ctx, name, registration)
	if err != nil {
		// SaFE may have started it all the same: the name stays known, so the pod is found or its
		// runner is removed later.
		if !s.remove(ctx, name, "SaFE did not take its pod") {
			s.seen[name] = time.Time{}
		}
		return err
	}
	s.seen[name] = now
	s.Logger.Info("started a runner", "name", name, "pod", pod.ID, "workspace", pod.Workspace)
	return nil
}

func (s *Scaler) remove(ctx context.Context, name, why string) bool {
	if err := s.Runners.Remove(ctx, name); err != nil {
		s.Logger.Warn("a runner could not be removed from GitHub", "name", name, "error", err)
		return false
	}
	s.Logger.Info("removed a runner", "name", name, "why", why)
	return true
}
