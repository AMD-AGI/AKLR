package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"reflect"
	"sort"
	"testing"
	"time"

	"github.com/actions/scaleset"
)

type fakeRunners struct {
	registered []string
	removed    []string
	busy       map[string]bool
	refuse     bool
}

func (f *fakeRunners) Register(_ context.Context, name string) (string, error) {
	f.registered = append(f.registered, name)
	return "registration", nil
}

func (f *fakeRunners) Remove(_ context.Context, name string) error {
	if f.busy[name] || f.refuse {
		return scaleset.JobStillRunningError
	}
	f.removed = append(f.removed, name)
	return nil
}

type fakeJobs struct{ acquired []int64 }

func (f *fakeJobs) AcquireJobs(_ context.Context, ids []int64) ([]int64, error) {
	f.acquired = append(f.acquired, ids...)
	return ids, nil
}

type fakePods struct {
	pods    map[string]Pod
	refuse  error
	deleted []string
}

func (f *fakePods) List(context.Context) ([]Pod, error) {
	var listed []Pod
	for _, pod := range f.pods {
		listed = append(listed, pod)
	}
	sort.Slice(listed, func(i, j int) bool { return listed[i].Name < listed[j].Name })
	return listed, nil
}

func (f *fakePods) Start(_ context.Context, name, _ string) (Pod, error) {
	if f.refuse != nil {
		return Pod{}, f.refuse
	}
	pod := Pod{ID: fmt.Sprintf("%s-x%d", name, len(f.pods)), Name: name, Workspace: "w", Phase: "Pending"}
	f.pods[name] = pod
	return pod, nil
}

func (f *fakePods) Delete(_ context.Context, pod Pod) error {
	f.deleted = append(f.deleted, pod.Name)
	delete(f.pods, pod.Name)
	return nil
}

func (f *fakePods) phase(name, phase string) {
	pod := f.pods[name]
	pod.Phase = phase
	f.pods[name] = pod
}

type bench struct {
	*Scaler
	runners *fakeRunners
	jobs    *fakeJobs
	pods    *fakePods
	clock   *clock
}

type clock struct{ now time.Time }

func newBench() bench {
	runners, jobs, pods := &fakeRunners{}, &fakeJobs{}, &fakePods{pods: map[string]Pod{}}
	clock := &clock{now: time.Unix(1_800_000_000, 0)}
	return bench{
		Scaler: &Scaler{
			Name: "shepherd-campaign", Runners: runners, Jobs: jobs, Pods: pods, Most: 3,
			Logger: slog.New(slog.DiscardHandler), Now: func() time.Time { return clock.now },
		},
		runners: runners, jobs: jobs, pods: pods, clock: clock,
	}
}

func (b bench) assigned(t *testing.T, count int) {
	t.Helper()
	message := &scaleset.RunnerScaleSetMessage{Statistics: &scaleset.RunnerScaleSetStatistic{TotalAssignedJobs: count}}
	if err := b.Scale(context.Background(), message); err != nil {
		t.Fatal(err)
	}
}

func TestEachAssignedJobGetsOnePodWithARunnerOfItsName(t *testing.T) {
	b := newBench()
	b.assigned(t, 2)
	if len(b.pods.pods) != 2 || len(b.runners.registered) != 2 {
		t.Fatalf("pods %v, registered %v", b.pods.pods, b.runners.registered)
	}
	for _, name := range b.runners.registered {
		if _, started := b.pods.pods[name]; !started {
			t.Fatalf("no pod is named %s", name)
		}
	}
	if err := b.Scale(context.Background(), nil); err != nil || len(b.pods.pods) != 2 {
		t.Fatalf("a poll without news changed the pods: %v", b.pods.pods)
	}
}

func TestTheJobsGitHubOffersAreAcquired(t *testing.T) {
	b := newBench()
	message := &scaleset.RunnerScaleSetMessage{
		Statistics:           &scaleset.RunnerScaleSetStatistic{},
		JobAvailableMessages: []*scaleset.JobAvailable{{}, {}},
	}
	message.JobAvailableMessages[0].RunnerRequestID = 7
	message.JobAvailableMessages[1].RunnerRequestID = 8
	if err := b.Scale(context.Background(), message); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(b.jobs.acquired, []int64{7, 8}) {
		t.Fatalf("acquired %v", b.jobs.acquired)
	}
}

func TestThereAreNeverMorePodsThanMost(t *testing.T) {
	b := newBench()
	b.assigned(t, 9)
	if len(b.pods.pods) != 3 {
		t.Fatalf("%d pods", len(b.pods.pods))
	}
}

func TestAPodThatEndedStaysOnSaFEWithoutItsRunnerAndIsReplacedWhileItsJobWaits(t *testing.T) {
	b := newBench()
	b.assigned(t, 1)
	first := b.runners.registered[0]
	b.pods.phase(first, "Failed")
	b.assigned(t, 1)
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.runners.removed, []string{first}) || len(b.pods.deleted) != 0 {
		t.Fatalf("removed %v, deleted %v", b.runners.removed, b.pods.deleted)
	}
	if len(b.pods.pods) != 2 || len(b.runners.registered) != 2 {
		t.Fatalf("pods %v", b.pods.pods)
	}
}

func TestAnEndedPodWhoseRunnerGitHubDoesNotRemoveIsTriedAgainOnTheNextPoll(t *testing.T) {
	b := newBench()
	b.assigned(t, 1)
	first := b.runners.registered[0]
	b.pods.phase(first, "Succeeded")
	b.runners.busy = map[string]bool{first: true}
	b.assigned(t, 0)
	if len(b.runners.removed) != 0 {
		t.Fatalf("removed %v", b.runners.removed)
	}
	b.runners.busy = nil
	b.assigned(t, 0)
	b.assigned(t, 0)
	if !reflect.DeepEqual(b.runners.removed, []string{first}) {
		t.Fatalf("removed %v", b.runners.removed)
	}
}

func TestAPodSaFENoLongerListsLosesItsRunnerOnceTheListHasSettled(t *testing.T) {
	b := newBench()
	b.assigned(t, 1)
	first := b.runners.registered[0]
	delete(b.pods.pods, first)
	b.assigned(t, 1)
	if len(b.runners.removed) != 0 || len(b.runners.registered) != 1 {
		t.Fatalf("a list that lags lost the pod: removed %v, registered %v", b.runners.removed, b.runners.registered)
	}
	b.clock.now = b.clock.now.Add(settle)
	b.runners.busy = map[string]bool{first: true}
	b.assigned(t, 0)
	b.runners.busy = nil
	b.assigned(t, 0)
	b.assigned(t, 0)
	if !reflect.DeepEqual(b.runners.removed, []string{first}) {
		t.Fatalf("removed %v", b.runners.removed)
	}
}

func TestAPendingPodNoJobWaitsForIsWithdrawnAndOneWithACampaignIsLeft(t *testing.T) {
	b := newBench()
	b.assigned(t, 2)
	running, pending := b.runners.registered[0], b.runners.registered[1]
	b.pods.phase(running, "Running")
	b.runners.busy = map[string]bool{running: true}
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.pods.deleted, []string{pending}) || !reflect.DeepEqual(b.runners.removed, []string{pending}) {
		t.Fatalf("deleted %v, removed %v", b.pods.deleted, b.runners.removed)
	}
	if _, left := b.pods.pods[running]; !left {
		t.Fatal("the running pod is gone")
	}
}

func TestWhenACampaignEndsItsPodGoesAndTheOneThatWaitsStays(t *testing.T) {
	b := newBench()
	b.assigned(t, 2)
	running, pending := b.runners.registered[1], b.runners.registered[0]
	b.pods.phase(running, "Running")
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.pods.deleted, []string{running}) {
		t.Fatalf("deleted %v, not the pod whose campaign ended, %s", b.pods.deleted, running)
	}
	if _, left := b.pods.pods[pending]; !left || len(b.runners.registered) != 2 {
		t.Fatal("the pod that waits for a GPU was withdrawn or replaced")
	}
}

func TestARunningPodWhoseRunnerIsIdleIsWithdrawnWhenNoJobWaits(t *testing.T) {
	b := newBench()
	b.assigned(t, 1)
	idle := b.runners.registered[0]
	b.pods.phase(idle, "Running")
	b.assigned(t, 0)
	if !reflect.DeepEqual(b.pods.deleted, []string{idle}) {
		t.Fatalf("deleted %v", b.pods.deleted)
	}
}

func TestAfterARestartThePodsOnSaFEAreCountedAndNotStartedAgain(t *testing.T) {
	b := newBench()
	b.assigned(t, 2)
	again := newBench()
	again.Pods, again.Runners = b.pods, b.runners
	again.assigned(t, 2)
	if len(b.pods.pods) != 2 || len(b.runners.registered) != 2 {
		t.Fatalf("pods %v, registered %v", b.pods.pods, b.runners.registered)
	}
}

func TestARunnerWhosePodSaFERefusesIsRemovedNowOrOnALaterPoll(t *testing.T) {
	b := newBench()
	b.pods.refuse = errors.New("no quota")
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.runners.removed, b.runners.registered) || len(b.runners.registered) != 1 {
		t.Fatalf("registered %v, removed %v", b.runners.registered, b.runners.removed)
	}
	b = newBench()
	b.pods.refuse = errors.New("no answer")
	b.runners.refuse = true
	b.assigned(t, 1)
	b.runners.refuse, b.pods.refuse = false, nil
	b.assigned(t, 0)
	if !reflect.DeepEqual(b.runners.removed, b.runners.registered[:1]) {
		t.Fatalf("registered %v, removed %v", b.runners.registered, b.runners.removed)
	}
}
