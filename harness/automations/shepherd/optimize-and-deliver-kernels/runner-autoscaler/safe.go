package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
)

//go:embed run-runner.sh
var runRunner string

var registrationText = regexp.MustCompile(`^[A-Za-z0-9+/=]+$`)

// SaFE starts, lists and deletes the scale set's pods through Primus-SaFE's API. A pod is a workload of
// one replica with one GPU, in the campaign's image, whose entry point is run-runner.sh.
type SaFE struct {
	Runner Runner // gpu-runner.json
	Image  string // stack.json's aiter_image
	Key    string
	Name   string // its pods' display names start with it: the scaler's Name
	Client *http.Client
}

func (s *SaFE) call(ctx context.Context, method, path string, body, answer any) error {
	var sent io.Reader
	if body != nil {
		text, err := json.Marshal(body)
		if err != nil {
			return err
		}
		sent = bytes.NewReader(text)
	}
	request, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(s.Runner.URL, "/")+"/api/v1"+path, sent)
	if err != nil {
		return err
	}
	request.Header.Set("Authorization", "Bearer "+s.Key)
	request.Header.Set("Content-Type", "application/json")
	client := s.Client
	if client == nil {
		client = &http.Client{Timeout: time.Minute}
	}
	response, err := client.Do(request)
	if err != nil {
		return fmt.Errorf("SaFE %s %s: %w", method, strings.SplitN(path, "?", 2)[0], err)
	}
	defer response.Body.Close()
	text, _ := io.ReadAll(io.LimitReader(response.Body, 16<<20))
	if response.StatusCode/100 != 2 {
		said := string(text)
		if len(said) > 300 {
			said = said[:300]
		}
		return fmt.Errorf("SaFE %s %s: %d %s", method, strings.SplitN(path, "?", 2)[0], response.StatusCode, said)
	}
	if answer == nil || len(bytes.TrimSpace(text)) == 0 {
		return nil
	}
	return json.Unmarshal(text, answer)
}

func (s *SaFE) List(ctx context.Context) ([]Pod, error) {
	var pods []Pod
	for _, workspace := range s.Runner.Workspaces {
		var listed struct {
			Items []struct {
				WorkloadID  string `json:"workloadId"`
				DisplayName string `json:"displayName"`
				Phase       string `json:"phase"`
				Message     string `json:"message"`
			} `json:"items"`
		}
		if err := s.call(ctx, http.MethodGet, "/workloads?limit=1000&workspaceId="+url.QueryEscape(workspace), nil, &listed); err != nil {
			return nil, err
		}
		for _, item := range listed.Items {
			if strings.HasPrefix(item.DisplayName, s.Name+"-") {
				pods = append(pods, Pod{ID: item.WorkloadID, Name: item.DisplayName, Workspace: workspace, Phase: item.Phase, Message: item.Message})
			}
		}
	}
	return pods, nil
}

// freeGPUs counts the workspace's nodes that take pods, and the GPUs no pod holds on them.
func (s *SaFE) freeGPUs(ctx context.Context, workspace string) (free, nodes int, err error) {
	var listed struct {
		Items []struct {
			Phase     string         `json:"phase"`
			Available bool           `json:"available"`
			Free      map[string]any `json:"availResources"`
		} `json:"items"`
	}
	if err := s.call(ctx, http.MethodGet, "/nodes?limit=1000&workspaceId="+url.QueryEscape(workspace), nil, &listed); err != nil {
		return 0, 0, err
	}
	for _, node := range listed.Items {
		if node.Phase == "Ready" && node.Available {
			count, _ := strconv.ParseFloat(fmt.Sprint(node.Free["amd.com/gpu"]), 64)
			free += int(count)
			nodes++
		}
	}
	return free, nodes, nil
}

// workspace is the one with the most free GPUs; among equals the one with the most nodes, then the first
// of Runner.Workspaces. A pod sent where no GPU is free waits in that workspace's queue, so it must not
// be one without nodes while another has some.
func (s *SaFE) workspace(ctx context.Context) (string, error) {
	best, most, largest := "", -1, -1
	for _, workspace := range s.Runner.Workspaces {
		free, nodes, err := s.freeGPUs(ctx, workspace)
		if err != nil {
			return "", err
		}
		if free > most || free == most && nodes > largest {
			best, most, largest = workspace, free, nodes
		}
	}
	if best == "" {
		return "", fmt.Errorf("runner.workspaces is empty")
	}
	return best, nil
}

func (s *SaFE) Start(ctx context.Context, name, registration string) (Pod, error) {
	if !registrationText.MatchString(registration) {
		return Pod{}, fmt.Errorf("the registration of %s is not base64", name)
	}
	workspace, err := s.workspace(ctx)
	if err != nil {
		return Pod{}, err
	}
	entry := "REGISTRATION='" + registration + "'\n" + runRunner
	body := map[string]any{
		"displayName":      name,
		"description":      "one GitHub Actions runner of the scale set " + s.Name,
		"workspaceId":      workspace,
		"groupVersionKind": map[string]string{"kind": s.Runner.Kind, "version": "v1"},
		"images":           []string{s.Image},
		"entryPoints":      []string{base64.StdEncoding.EncodeToString([]byte(entry))},
		"resources": []map[string]any{{
			"replica": 1, "gpu": "1", "cpu": s.Runner.CPU, "memory": s.Runner.Memory,
			"sharedMemory": s.Runner.SharedMemory, "ephemeralStorage": s.Runner.EphemeralStorage,
		}},
		"timeout": s.Runner.TimeoutMinutes * 60,
	}
	var made struct {
		WorkloadID string `json:"workloadId"`
	}
	if err := s.call(ctx, http.MethodPost, "/workloads", body, &made); err != nil {
		return Pod{}, err
	}
	if made.WorkloadID == "" {
		return Pod{}, fmt.Errorf("SaFE named no workload for %s", name)
	}
	return Pod{ID: made.WorkloadID, Name: name, Workspace: workspace, Phase: "Pending"}, nil
}

func (s *SaFE) Delete(ctx context.Context, pod Pod) error {
	return s.call(ctx, http.MethodDelete, "/workloads/"+url.PathEscape(pod.ID), nil, nil)
}
