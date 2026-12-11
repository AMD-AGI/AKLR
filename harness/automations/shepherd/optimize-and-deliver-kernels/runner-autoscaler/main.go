// runner-autoscaler keeps one runner per waiting campaign, each in a pod of its own on Primus-SaFE. It
// listens to a GitHub runner scale set (github.com/actions/scaleset), registers a one-time runner for each
// job GitHub assigns to it, and starts a one-GPU pod that runs run-runner.sh with the registration.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	"github.com/actions/scaleset"
	"github.com/actions/scaleset/listener"
)

func main() {
	url := flag.String("url", "", "where the scale set is registered: https://github.com/<owner>/<repo> or https://github.com/<org>")
	name := flag.String("name", "shepherd-campaign", "the scale set's name, which is the label of the campaign's runs-on")
	group := flag.String("runner-group", scaleset.DefaultRunnerGroup, "the runner group of the scale set")
	config := flag.String("config", "", "gpu-runner.json, the pod a runner gets")
	stack := flag.String("stack", "", "AKLR's stack.json, whose aiter_image is the image of a runner's pod")
	flag.Parse()
	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if err := run(ctx, logger, *url, *name, *group, *config, *stack); err != nil && !errors.Is(err, context.Canceled) {
		logger.Error("stopped", "error", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, logger *slog.Logger, url, name, group, config, stack string) error {
	if url == "" || config == "" || stack == "" {
		return errors.New("-url, -config and -stack are required")
	}
	runner, image, err := readConfig(config, stack)
	if err != nil {
		return err
	}
	key, err := os.ReadFile(os.Getenv("SHEPHERD_SAFE_KEY_FILE"))
	if err != nil {
		return fmt.Errorf("SHEPHERD_SAFE_KEY_FILE: %w", err)
	}
	if strings.TrimSpace(string(key)) == "" {
		return errors.New("SHEPHERD_SAFE_KEY_FILE is empty")
	}
	client, err := newClient(url)
	if err != nil {
		return err
	}
	scaleSet, err := scaleSetOf(ctx, client, name, group)
	if err != nil {
		return err
	}
	client.SetSystemInfo(systemInfo(scaleSet.ID))
	owner, _ := os.Hostname()
	session, err := client.MessageSessionClient(ctx, scaleSet.ID, owner)
	if err != nil {
		return fmt.Errorf("no message session: %w", err)
	}
	defer session.Close(context.Background())

	listening, err := listener.New(session, listener.Config{ScaleSetID: scaleSet.ID, MaxRunners: runner.MaxConcurrent, Logger: logger})
	if err != nil {
		return err
	}
	// Another repository's scale set of the same name may have pods in the same workspaces.
	sum := sha256.Sum256([]byte(strings.ToLower(strings.TrimRight(url, "/"))))
	prefix := name + "-" + hex.EncodeToString(sum[:3])
	scaler := &Scaler{
		Name:    prefix,
		Runners: scaleSetRunners{client: client, scaleSetID: scaleSet.ID},
		Jobs:    session,
		Pods:    &SaFE{Runner: runner, Image: image, Key: strings.TrimSpace(string(key)), Name: prefix},
		Most:    runner.MaxConcurrent,
		Logger:  logger,
	}
	logger.Info("listening", "scaleSet", name, "pods", prefix+"-*", "id", scaleSet.ID, "runnerGroup", group, "most", runner.MaxConcurrent)
	return listening.Run(ctx, scaler)
}

// Runner is gpu-runner.json: where on SaFE a runner's pod is asked for, and how large it is.
type Runner struct {
	URL              string   `json:"url"`
	Workspaces       []string `json:"workspaces"`
	Kind             string   `json:"kind"`
	MaxConcurrent    int      `json:"max_concurrent"`
	CPU              string   `json:"cpu"`
	Memory           string   `json:"memory"`
	SharedMemory     string   `json:"sharedMemory"`
	EphemeralStorage string   `json:"ephemeralStorage"`
	TimeoutMinutes   int      `json:"timeout_minutes"`
}

func readConfig(path, stack string) (Runner, string, error) {
	var runner Runner
	var versions struct {
		Image string `json:"aiter_image"`
	}
	text, err := os.ReadFile(path)
	if err != nil {
		return Runner{}, "", err
	}
	if err := json.Unmarshal(text, &runner); err != nil {
		return Runner{}, "", fmt.Errorf("%s: %w", path, err)
	}
	if !strings.HasPrefix(runner.URL, "https://") || len(runner.Workspaces) == 0 || runner.Kind == "" ||
		runner.MaxConcurrent < 1 || runner.TimeoutMinutes < 1 || runner.CPU == "" || runner.Memory == "" ||
		runner.SharedMemory == "" || runner.EphemeralStorage == "" {
		return Runner{}, "", fmt.Errorf("%s needs url, workspaces, kind, max_concurrent, cpu, memory, sharedMemory, ephemeralStorage and timeout_minutes", path)
	}
	text, err = os.ReadFile(stack)
	if err != nil {
		return Runner{}, "", err
	}
	if err := json.Unmarshal(text, &versions); err != nil {
		return Runner{}, "", fmt.Errorf("%s: %w", stack, err)
	}
	if !strings.Contains(versions.Image, "@sha256:") {
		return Runner{}, "", fmt.Errorf("%s: aiter_image is not pinned by digest", stack)
	}
	return runner, versions.Image, nil
}

// newClient signs in as the GitHub App when its three values are set, and with GITHUB_TOKEN otherwise.
func newClient(url string) (*scaleset.Client, error) {
	if id := os.Getenv("SHEPHERD_APP_CLIENT_ID"); id != "" {
		installation, err := strconv.ParseInt(os.Getenv("SHEPHERD_APP_INSTALLATION_ID"), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("SHEPHERD_APP_INSTALLATION_ID: %w", err)
		}
		key, err := os.ReadFile(os.Getenv("SHEPHERD_APP_PRIVATE_KEY_FILE"))
		if err != nil {
			return nil, fmt.Errorf("SHEPHERD_APP_PRIVATE_KEY_FILE: %w", err)
		}
		return scaleset.NewClientWithGitHubApp(scaleset.ClientWithGitHubAppConfig{
			GitHubConfigURL: url,
			GitHubAppAuth:   scaleset.GitHubAppAuth{ClientID: id, InstallationID: installation, PrivateKey: string(key)},
			SystemInfo:      systemInfo(0),
		})
	}
	token := os.Getenv("GITHUB_TOKEN")
	if token == "" {
		return nil, errors.New("no credential: set the App's SHEPHERD_APP_* values, or GITHUB_TOKEN")
	}
	return scaleset.NewClientWithPersonalAccessToken(scaleset.NewClientWithPersonalAccessTokenConfig{
		GitHubConfigURL: url, PersonalAccessToken: token, SystemInfo: systemInfo(0),
	})
}

func systemInfo(scaleSetID int) scaleset.SystemInfo {
	return scaleset.SystemInfo{System: "shepherd", Subsystem: "runner-autoscaler", Version: "1", CommitSHA: "NA", ScaleSetID: scaleSetID}
}

// scaleSetOf is the scale set of that name in the runner group, made when the group has none. It stays
// when this program ends, so campaigns queue for it meanwhile.
func scaleSetOf(ctx context.Context, client *scaleset.Client, name, group string) (*scaleset.RunnerScaleSet, error) {
	groupID := 1
	if group != scaleset.DefaultRunnerGroup {
		found, err := client.GetRunnerGroupByName(ctx, group)
		if err != nil {
			return nil, fmt.Errorf("no runner group %q: %w", group, err)
		}
		groupID = found.ID
	}
	found, err := client.GetRunnerScaleSet(ctx, groupID, name)
	if err != nil {
		return nil, fmt.Errorf("the scale set %q could not be read: %w", name, err)
	}
	if found != nil {
		return found, nil
	}
	made, err := client.CreateRunnerScaleSet(ctx, &scaleset.RunnerScaleSet{
		Name:          name,
		RunnerGroupID: groupID,
		Labels:        []scaleset.Label{{Name: name}},
		RunnerSetting: scaleset.RunnerSetting{DisableUpdate: true},
	})
	if err != nil {
		return nil, fmt.Errorf("the scale set %q could not be made: %w", name, err)
	}
	return made, nil
}

// scaleSetRunners registers and removes the scale set's one-time runners.
type scaleSetRunners struct {
	client     *scaleset.Client
	scaleSetID int
}

func (r scaleSetRunners) Register(ctx context.Context, name string) (string, error) {
	made, err := r.client.GenerateJitRunnerConfig(ctx, &scaleset.RunnerScaleSetJitRunnerSetting{Name: name}, r.scaleSetID)
	if err != nil {
		return "", err
	}
	return made.EncodedJITConfig, nil
}

func (r scaleSetRunners) Remove(ctx context.Context, name string) error {
	found, err := r.client.GetRunnerByName(ctx, name)
	if err != nil || found == nil {
		return err
	}
	return r.client.RemoveRunner(ctx, int64(found.ID))
}
