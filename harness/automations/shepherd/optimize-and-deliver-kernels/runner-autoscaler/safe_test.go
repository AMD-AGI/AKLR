package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type fakeSaFE struct {
	t       *testing.T
	free    map[string]string // per workspace, the nodes' JSON
	posted  map[string]any
	deleted string
}

func (f *fakeSaFE) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("Authorization") != "Bearer a-key" {
		http.Error(w, "no key", http.StatusUnauthorized)
		return
	}
	workspace := r.URL.Query().Get("workspaceId")
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/api/v1/nodes":
		io.WriteString(w, f.free[workspace])
	case r.Method == http.MethodGet && r.URL.Path == "/api/v1/workloads":
		if workspace == "two" {
			io.WriteString(w, `{"totalCount":0,"items":null}`)
			return
		}
		io.WriteString(w, `{"items":[
			{"workloadId":"shepherd-campaign-0a-x1","displayName":"shepherd-campaign-0a","phase":"Running"},
			{"workloadId":"shepherd-campaign-0b-x2","displayName":"shepherd-campaign-0b","phase":"Failed","message":"evicted"},
			{"workloadId":"other-x3","displayName":"shepherd-campaigns","phase":"Running"}]}`)
	case r.Method == http.MethodPost && r.URL.Path == "/api/v1/workloads":
		json.NewDecoder(r.Body).Decode(&f.posted)
		io.WriteString(w, `{"workloadId":"shepherd-campaign-0c-x9"}`)
	case r.Method == http.MethodDelete:
		f.deleted = r.URL.Path
	default:
		http.NotFound(w, r)
	}
}

func safeAt(t *testing.T, fake *fakeSaFE) *SaFE {
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	return &SaFE{
		Runner: Runner{
			URL: server.URL, Workspaces: []string{"one", "two"}, Kind: "PyTorchJob", MaxConcurrent: 8,
			CPU: "12", Memory: "64Gi", SharedMemory: "16Gi", EphemeralStorage: "36Gi", TimeoutMinutes: 540,
		},
		Image: "an/image@sha256:abc", Key: "a-key", Name: "shepherd-campaign",
	}
}

const nodes = `{"items":[
	{"phase":"Ready","available":true,"availResources":{"amd.com/gpu":%s}},
	{"phase":"NotReady","available":true,"availResources":{"amd.com/gpu":8}},
	{"phase":"Ready","available":false,"availResources":{"amd.com/gpu":8}}]}`

func TestThePodsAreTheWorkloadsNamedAfterTheScaleSet(t *testing.T) {
	pods, err := safeAt(t, &fakeSaFE{}).List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := []Pod{
		{ID: "shepherd-campaign-0a-x1", Name: "shepherd-campaign-0a", Workspace: "one", Phase: "Running"},
		{ID: "shepherd-campaign-0b-x2", Name: "shepherd-campaign-0b", Workspace: "one", Phase: "Failed", Message: "evicted"},
	}
	if len(pods) != 2 || pods[0] != want[0] || pods[1] != want[1] {
		t.Fatalf("%+v", pods)
	}
	if pods[0].Ended() || pods[0].Pending() || !pods[1].Ended() {
		t.Fatal("the phases are misread")
	}
}

func TestAPodIsOneGPUInTheCampaignsImageWhereTheMostGPUsAreFree(t *testing.T) {
	fake := &fakeSaFE{free: map[string]string{
		"one": strings.Replace(nodes, "%s", "1", 1),
		"two": strings.Replace(nodes, "%s", "3", 1),
	}}
	pod, err := safeAt(t, fake).Start(context.Background(), "shepherd-campaign-0c", "abc+/=")
	if err != nil {
		t.Fatal(err)
	}
	if pod != (Pod{ID: "shepherd-campaign-0c-x9", Name: "shepherd-campaign-0c", Workspace: "two", Phase: "Pending"}) {
		t.Fatalf("%+v", pod)
	}
	posted := fake.posted
	if posted["displayName"] != "shepherd-campaign-0c" || posted["workspaceId"] != "two" || posted["timeout"] != float64(540*60) {
		t.Fatalf("%v", posted)
	}
	if posted["images"].([]any)[0] != "an/image@sha256:abc" || posted["groupVersionKind"].(map[string]any)["kind"] != "PyTorchJob" {
		t.Fatalf("%v", posted)
	}
	resources := posted["resources"].([]any)[0].(map[string]any)
	if resources["gpu"] != "1" || resources["replica"] != float64(1) || resources["cpu"] != "12" || resources["ephemeralStorage"] != "36Gi" {
		t.Fatalf("%v", resources)
	}
	entry, _ := base64.StdEncoding.DecodeString(posted["entryPoints"].([]any)[0].(string))
	if !strings.HasPrefix(string(entry), "REGISTRATION='abc+/='\n") || !strings.HasSuffix(string(entry), runRunner) {
		t.Fatalf("the entry point is %q", entry)
	}
	if _, has := posted["env"]; has {
		t.Fatal("the pod's environment is set")
	}
}

func TestWhereNoGPUIsFreeThePodWaitsInAWorkspaceThatHasNodes(t *testing.T) {
	fake := &fakeSaFE{free: map[string]string{"one": `{"totalCount":0,"items":null}`, "two": strings.Replace(nodes, "%s", "0", 1)}}
	pod, err := safeAt(t, fake).Start(context.Background(), "shepherd-campaign-0c", "abc")
	if err != nil || pod.Workspace != "two" {
		t.Fatalf("%+v %v", pod, err)
	}
	fake.free["one"] = strings.Replace(nodes, "%s", "0", 1)
	pod, err = safeAt(t, fake).Start(context.Background(), "shepherd-campaign-0c", "abc")
	if err != nil || pod.Workspace != "one" {
		t.Fatalf("among equals it is not the first: %+v %v", pod, err)
	}
}

func TestARegistrationThatIsNotBase64StartsNothing(t *testing.T) {
	fake := &fakeSaFE{}
	if _, err := safeAt(t, fake).Start(context.Background(), "shepherd-campaign-0c", "abc'; id; '"); err == nil || fake.posted != nil {
		t.Fatalf("%v %v", err, fake.posted)
	}
}

func TestAPodIsDeletedByItsWorkloadAndAnErrorSaysWhatSaFESaid(t *testing.T) {
	fake := &fakeSaFE{}
	safe := safeAt(t, fake)
	if err := safe.Delete(context.Background(), Pod{ID: "shepherd-campaign-0a-x1"}); err != nil || fake.deleted != "/api/v1/workloads/shepherd-campaign-0a-x1" {
		t.Fatalf("%v %q", err, fake.deleted)
	}
	safe.Key = "another"
	if _, err := safe.List(context.Background()); err == nil || !strings.Contains(err.Error(), "401 no key") || strings.Contains(err.Error(), "another") {
		t.Fatalf("%v", err)
	}
}

func TestTheRunnerIsReadFromItsJSONFileAndTheImageFromTheStack(t *testing.T) {
	runner, image, err := readConfig("../../gpu-runner.json", "../../../../../stack.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(runner.Workspaces) == 0 || runner.Kind != "PyTorchJob" || !strings.Contains(image, "@sha256:") {
		t.Fatalf("%+v %s", runner, image)
	}
}
